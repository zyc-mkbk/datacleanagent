"""One isolated AgentScope turn with no tools, files, data or Val history."""
from __future__ import annotations

import hashlib
import json

from agentscope.agent import Agent, ModelConfig, ReActConfig
from agentscope.message import UserMsg
from agentscope.tool import Toolkit

from agent.runtime import make_model


OPTIMIZATION_PROMPT = """你是 Data Clean Agent。验证选优已经结束，当前只负责加速冻结脚本的离线重放。

必须完整保留清洗规则、匹配键、阈值、排除自身的条件、证据的顺序和数量、去重与缺失值处理、
入组与时间边界、输出的行列顺序、格式和审计记录。不改变检测或修复判断，不使用数据样本或 Test 信息。

宿主提供静态分析发现的候选点，每处都在遍历当前记录时又扫描同组的行号列表。
唯一允许的操作是在原过滤条件之后按原顺序取足所需证据即停止，不能先截断再过滤。
ordered_slice 表示原代码只消费前 limit 个匹配项，truth_and_first 表示只判断非空并使用第一个匹配项。
选择值得优化且能保持行为的候选编号。需要遍历全组、改变顺序或有任何不确定性时跳过该处。
只返回一个 JSON 对象，格式为 {"sites":[1,2]}。无需修改时返回 {"sites":[]}。禁止输出代码或其他字段。"""


def _parse_sites(text: str, candidates: list[dict], usage: dict) -> list[int]:
    """Accept one JSON plan. Keep any model reasoning or arbitrary text out of the plan and logs."""
    text = text.strip()
    if text.startswith("<think>"):
        _, closing, text = text.partition("</think>")
        if not closing:
            raise ValueError("unterminated reasoning block")
        text = text.strip()
        usage["reasoning_wrapper"] = True
    if text.startswith("```"):
        lines = text.splitlines()
        if (len(lines) < 3 or lines[0].strip().lower() not in ("```json", "```")
                or lines[-1].strip() != "```"):
            raise ValueError("invalid JSON fence")
        text = "\n".join(lines[1:-1]).strip()
        usage["json_fence"] = True

    def single_field(pairs):
        if len(pairs) != 1 or pairs[0][0] != "sites":
            raise ValueError("invalid optimization object")
        return dict(pairs)

    usage["reply_format"] = "empty" if not text else "object" if text.startswith("{") else "other"
    plan = json.loads(text, object_pairs_hook=single_field)
    if type(plan) is not dict or type(plan.get("sites")) is not list:
        raise ValueError("invalid optimization plan")
    ids = plan["sites"]
    allowed = {c["id"] for c in candidates}
    if any(type(i) is not int or i not in allowed for i in ids) or len(ids) != len(set(ids)):
        raise ValueError("invalid optimization IDs")
    return ids


async def choose_sites(candidates: list[dict], usage: dict) -> list[int]:
    model = make_model()
    try:
        usage.update(model=model.model, prompt_sha256=hashlib.sha256(OPTIMIZATION_PROMPT.encode()).hexdigest())
        agent = Agent(name="Data Clean Agent", model=model, toolkit=Toolkit(),
                      system_prompt=OPTIMIZATION_PROMPT,
                      model_config=ModelConfig(max_retries=0),
                      react_config=ReActConfig(max_iters=1, interruption_raise_cancelled_error=True))
        message = UserMsg(name="user", content=json.dumps({"candidates": candidates}))
        reply = await agent.reply(message)
        if reply.usage:
            for key in ("input_tokens", "output_tokens"):
                value = getattr(reply.usage, key, None)
                if type(value) is int:
                    usage[key] = value
        return _parse_sites(reply.get_text_content(), candidates, usage)
    finally:
        await model.aclose()
