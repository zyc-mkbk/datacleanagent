"""Independent ICD AgentScope session for one public terminology query."""

import sys
from pathlib import Path

from agentscope.agent import Agent, ReActConfig
from agentscope.tool import TaskCreate, TaskGet, TaskList, TaskUpdate, Toolkit

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icd_agent.connector import ICD, normalize
from lib.terminology.runtime import QUERY_GUIDE, SKILL_TEMPLATE, minimax
from lib.terminology.workspace import allow_workspace

__all__ = ["ICD", "normalize", "build_agent", "build_query_agent", "build_cohort_agent"]
QUERY_PROMPT = (
    "先用 Skill 阅读 coding-icd10。仅核验已有 ICD-9-CM 或 ICD-10-CM 诊断词条，区分版本，不重新编码。\n"
    + QUERY_GUIDE
)
QUERY_SKILLS = (Path(__file__).resolve().parent / "skills" / "coding-icd10",)


def build_agent(model, ws, *, prompt=QUERY_PROMPT, name="ICD"):
    toolkit = Toolkit(
        tools=[TaskCreate(), TaskList(), TaskGet(), TaskUpdate(), *ws.tools()],
        skills_or_loaders=[str(path) for path in QUERY_SKILLS],
        skill_instruction_template=SKILL_TEMPLATE,
    )
    bot = Agent(
        name=name,
        model=model,
        system_prompt=prompt,
        toolkit=toolkit,
        react_config=ReActConfig(max_iters=16, structured_output_grace_iters=3),
    )
    allow_workspace(bot)
    return bot


def build_cohort_agent(model, evidence_tool):
    """A separate, optional session with a single host-bound public-code tool."""
    return Agent(
        name="ICD",
        system_prompt=("仅核查本次任务的公开诊断码。必须调用一次 lookup_bound_icd，不接收患者数据。"
                       "以工具证据为准，多候选、近似与反向索引保留歧义。采纳权在主清洗 Agent。"),
        model=model,
        toolkit=Toolkit(tools=[evidence_tool]),
        react_config=ReActConfig(max_iters=3),
    )


def build_query_agent(ws):
    return build_agent(minimax(), ws)


if __name__ == "__main__":
    from knowledge.cli import cli

    cli("icd")
