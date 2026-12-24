"""Opt-in AgentScope tools. Host chooses the directory and phase, never the model."""

import json

from agentscope.message import TextBlock
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, ToolChunk

from .review import LIMIT, assess


def _object(properties, *required):
    return dict(type="object", properties=properties, required=list(required), additionalProperties=False)


def _list(items):
    return dict(type="array", maxItems=LIMIT, items=items)


VERSION = dict(type="string", enum=["9", "10"])
CODE = dict(type="string", maxLength=10)
DEFINITION = _object(dict(version=VERSION, include=_list(CODE), exclude=_list(CODE)), "version", "include")
CANDIDATE = _object(dict(version=VERSION, code=CODE), "version", "code")


def _tool(fn, description, schema):
    return FunctionTool(fn, description=description, input_schema=schema,
                        is_concurrency_safe=False, is_read_only=False,
                        permission=PermissionDecision(behavior=PermissionBehavior.ALLOW,
                                                      message="仅写宿主指定的独立 ICD 审核目录"))


def _response(obj):
    return ToolChunk(content=[TextBlock(text=json.dumps(obj, ensure_ascii=False))], state="success")


def _summary(data):
    rows = []
    for row in data["rows"]:
        flags = {e["flags"] for g in row["evidence"] for e in g["entries"]}
        rows.append({k: v for k, v in row.items() if k != "evidence"} | dict(flags=sorted(flags)))
    return dict(definition=data["definition"], provenance=data["provenance"], rows=rows)


async def _delegate(session, definition, candidates, model):
    """Only pre-validated public terms may reach an explicitly supplied model."""
    from agentscope.message import UserMsg
    from .agent import build_cohort_agent

    if session.directory.exists():
        raise FileExistsError("请为新审核指定新目录")
    data = assess(definition, candidates, gem=session.gem)
    if any(r["kind"] == "not_found" for r in data["rows"]):
        # Keep unrecognised literals local, including accidental identifier-like strings.
        return session._record(data, "local_unknown")
    called = False

    def lookup_bound_icd():
        nonlocal called
        called = True
        return _response(_summary(data))

    bound = _tool(lookup_bound_icd, "只读本次固定的公开编码及审核证据", _object({}))
    specialist = build_cohort_agent(model, bound)
    prompt = dict(definition=data["definition"], candidates=data["requested"])
    await specialist.reply(UserMsg(name="cleaner", content=json.dumps(prompt)))
    if not called:
        raise ValueError("ICD Agent 没有查询绑定的证据，不得采纳模型文本")
    # Neither a model's prose nor its proposed codes can replace the host-bound evidence.
    return session._record(data, "agentscope_icd")


def review_tool(session, *, specialist_model=None):
    async def review_icd_codes(definition, candidates):
        if specialist_model is None:
            packet = session.request(definition, candidates)
        else:
            packet = await _delegate(session, definition, candidates, specialist_model)
        return _response(dict(request_sha256=packet["sha256"], phase=session.phase,
                              route=packet["data"]["route"], **_summary(packet["data"])))

    return _tool(review_icd_codes,
                 "按明确的 ICD 入组条件核验公开诊断码。类别须用 *，如 K29*。仅一次请求，禁止患者资料。"
                 "反向仅为索引，组合或近似证据不可直接采纳。完整 GEM 行号与分组留在宿主审核目录。",
                 _object(dict(definition=DEFINITION, candidates=_list(CANDIDATE)), "definition", "candidates"))


def adoption_tool(session):
    """For the main cleaning agent only. Freezing stays outside the tool surface."""
    def adopt_icd_codes(request_sha256, selected):
        packet = session.adopt(request_sha256, selected)
        return _response(dict(adoption_sha256=packet["sha256"], **packet["data"]))

    return _tool(adopt_icd_codes,
                 "由主清洗 Agent 明确选择采纳的行 id。supported 代表纳入，unsupported 代表排除。"
                 "待复核项不可采纳。未选项保持待复核。每次审核仅能提交一次。",
                 _object(dict(request_sha256={"type": "string", "pattern": "^[a-f0-9]{64}$"},
                              selected=_list({"type": "string"})), "request_sha256", "selected"))


def main_tools(session, *, specialist_model=None):
    """Direct deterministic consultation without a second model. Nothing registers by default."""
    return [review_tool(session, specialist_model=specialist_model), adoption_tool(session)]
