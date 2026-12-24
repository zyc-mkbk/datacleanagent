"""A bound AgentScope tool per source. No raw-file access or free-form egress."""

import json
from agentscope.message import TextBlock
from agentscope.permission import PermissionBehavior, PermissionDecision
from agentscope.tool import FunctionTool, ToolChunk


def as_tool(resource, term, *, relations=False):
    """Only the host selects the term and resource. Reuse the result within this call."""
    answer = None

    async def lookup():
        nonlocal answer
        if answer is None:
            answer = await resource.query(term, relations=relations)
        return ToolChunk(content=[TextBlock(text=json.dumps(answer, ensure_ascii=False))], state="success")

    lookup.__name__ = "query_" + resource.name
    return FunctionTool(
        lookup,
        description=f"查询当前已授权术语的 {resource.name.upper()} 编码、名称和知识来源。无需参数。",
        input_schema={"type": "object", "properties": {}, "additionalProperties": False},
        is_read_only=True,
        is_concurrency_safe=False,
        permission=PermissionDecision(
            behavior=PermissionBehavior.ALLOW, message="仅查询当前绑定的知识库和术语"
        ),
    )
