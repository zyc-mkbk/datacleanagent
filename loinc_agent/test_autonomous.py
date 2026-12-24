"""Exercise AgentScope's native tools offline with a scripted model and lab catalogue."""

import asyncio
import hashlib
import json

import httpx
import pytest
from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel

from . import agent
from . import main
from . import report
from .tools import Loinc, SEARCH, LOOKUP
from .test_agent import CODE, LAB, official


def simulate(actions, status="mapped", code=CODE, server=official, *, audit=False, errors=(), table=None):
    answer = dict(status=status, code=code, reason="模拟证据", missing="" if audit else "未提供具体仪器", context_effect="")
    steps = [*actions, ("GenerateStructuredOutput", answer)]
    requests = []

    def respond(request):
        body = request.content.decode()
        assert request.url.host == "model.invalid"
        assert all(s not in body for s in ("12345678", "LOCAL_IDENTIFIER", "TEST_PASSWORD", str(agent.ROOT)))
        payload = json.loads(body)
        assert {t["function"]["name"] for t in payload["tools"]} == agent.NATIVE
        name, args = steps[len(requests)]
        requests.append(payload["messages"])
        call = dict(id=f"c{len(requests)}", type="function",
                    function=dict(name=name, arguments=json.dumps(args)))
        msg = dict(role="assistant", content=None, tool_calls=[call])
        return httpx.Response(200, json=dict(id="test", object="chat.completion", model="offline", created=1,
            choices=[dict(index=0, message=msg, finish_reason="tool_calls")],
            usage=dict(prompt_tokens=3, completion_tokens=4, total_tokens=7)))

    async def run():
        async with (httpx.AsyncClient(transport=httpx.MockTransport(server), auth=("test", "TEST_PASSWORD")) as c,
                    httpx.AsyncClient(transport=httpx.MockTransport(respond)) as m):
            model = OpenAIChatModel(model="offline", stream=False, max_retries=0,
                credential=OpenAICredential(api_key="mock", base_url="https://model.invalid/v1"),
                client_kwargs={"http_client": m, "max_retries": 0})
            if audit:
                return await main.align(model, Loinc(c), LAB)
            return await agent.decide(model, c, "S01" if table is not None else LAB, table=table)

    result = asyncio.run(run())
    assert [c["name"] for c in result["calls"]] == [name for name, _ in steps]
    assert tuple(c.get("error", c["state"]) for c in result["calls"] if c["state"] != "success") == errors
    if audit:
        assert result["proposal"] == {"status": status, "code": code}
    else:
        assert result["decision"] == answer
    return result, requests


def test_native_task_tools_and_unmodified_openmed_skill():
    result, requests = simulate([
        ("TaskCreate", {"subject": "Resolve specimen", "description": "Verify urine measurement"}),
        ("TaskList", {}), ("TaskGet", {"task_id": "1"}),
        ("Skill", {"skill": "mapping-loinc"}),
        ("TaskUpdate", {"task_id": "1", "status": "completed"}),
        ("TaskGet", {"task_id": "1"}),
    ])
    def last_tool(messages):
        return str(next(m["content"] for m in reversed(messages) if m["role"] == "tool"))

    assert "Resolve specimen" in last_tool(requests[2])
    assert "Verify urine measurement" in last_tool(requests[3])
    assert "A LOINC code is a fully specified observation" in last_tool(requests[4])
    assert "completed" in last_tool(requests[-1]).lower()
    assert result["calls"][3]["openmed_read"]
    assert not result["verified_code"]


def script_actions():
    script = f"""import requests, json
q=json.load(open('item.json'))['label']
hits=requests.get({SEARCH!r},params={{'query':q}}).json().get('Results',[])
for hit in hits:
    code=hit['LOINC_NUM']
    data=requests.get({LOOKUP!r},params={{'system':'http://loinc.org','code':code}}).json()
    print(data.get('parameter',[]))
"""
    return [("Write", {"file_path": "/work/check.py", "content": script}),
            ("Bash", {"command": "python check.py"})]


def test_agent_can_skip_optional_tools_and_report_missing_detail(mac_sandbox):
    result, _ = simulate(script_actions())
    assert result["verified_code"] == CODE and result["decision"]["missing"]
    assert result["definitions"][CODE]["STATUS"] == "ACTIVE"


def test_strict_pilot_uses_same_scripts_and_records_native_reads(mac_sandbox):
    result, _ = simulate([("Skill", {"skill": "mapping-loinc"}),
                          ("Read", {"file_path": "/work/context.json"}), *script_actions()], audit=True)
    assert result["status"] == "mapped" and result["code"] == CODE
    assert result["skill_read"] and result["context_used"] and result["model_requests"] == 5
    assert len(result["api"]) == 2 and result["usage"]["input_tokens"] == 15
    assert result["searches"]["Glucose"][0]["code"] == CODE
    report.check_entry(LAB, result, "2.83")


def test_strict_pilot_needs_context_for_ambiguous_input(mac_sandbox):
    r, _ = simulate([("Skill", {"skill": "mapping-loinc"}), *script_actions()], audit=True)
    assert r["status"] == "failed" and "上下文" in r["guard"] and not r["code"]


@pytest.mark.parametrize("status,code", [("review", ""), ("mapped", CODE)])
def test_preserve_model_decision_without_attesting_unchecked_code(status, code):
    result, _ = simulate([], status, code)
    assert not result["verified_code"] and not result["definitions"]


def test_old_code_or_failed_request_never_supplies_verified_code(mac_sandbox):
    def inactive(request):
        if request.url.host == "fhir.loinc.org":
            body = official(request).json()
            body["parameter"].append({"name": "inactive", "valueBoolean": True})
            return httpx.Response(200, json=body)
        return official(request)

    result, _ = simulate(script_actions(), server=inactive)
    assert result["verified_code"] == ""
    result, _ = simulate(script_actions(), server=lambda req: httpx.Response(503))
    assert not result["verified_code"] and result["api"][0]["http"] == 503


def test_new_entry_reads_only_frozen_selection(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "OUT", tmp_path)
    assert agent.load_item("demo")["project"]["item"] == "demo"
    incomplete = agent.load_item("demo-ambiguous")
    assert "ambiguous" not in json.dumps(incomplete)
    assert not incomplete["project"]["fluid"] and not incomplete["project"]["unit"]
    raw = json.dumps({"pilot": [LAB]}).encode()
    (tmp_path / "selection.json").write_bytes(raw)
    (tmp_path / "pilot").mkdir()
    (tmp_path / "pilot/run.json").write_text(json.dumps({
        "sha256": {"output/selection.json": hashlib.sha256(raw).hexdigest()}}))
    assert agent.load_item("S01") == LAB
    with pytest.raises(SystemExit, match="仅支持"):
        agent.load_item("../data")
    (tmp_path / "selection.json").write_bytes(raw + b" ")
    with pytest.raises(SystemExit, match="校验失败"):
        agent.load_item("S01")
