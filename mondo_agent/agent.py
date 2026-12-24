"""Independent MONDO AgentScope session for one public terminology query."""

import sys
from pathlib import Path

from agentscope.agent import Agent, ReActConfig
from agentscope.tool import TaskCreate, TaskGet, TaskList, TaskUpdate, Toolkit

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from mondo_agent.connector import MONDO
from lib.terminology.runtime import QUERY_GUIDE, SKILL_TEMPLATE, minimax
from lib.terminology.workspace import allow_workspace

__all__ = ["MONDO", "build_agent", "build_query_agent"]
QUERY_PROMPT = (
    "核验 MONDO 疾病概念、精确同义词及本体关系。保留多个候选，不能把父类或子类当作同一疾病。\n"
    + QUERY_GUIDE
)
QUERY_SKILLS = ()


def build_agent(model, ws, *, prompt=QUERY_PROMPT):
    toolkit = Toolkit(
        tools=[TaskCreate(), TaskList(), TaskGet(), TaskUpdate(), *ws.tools()],
        skills_or_loaders=[str(path) for path in QUERY_SKILLS],
        skill_instruction_template=SKILL_TEMPLATE,
    )
    bot = Agent(
        name="MONDO",
        model=model,
        system_prompt=prompt,
        toolkit=toolkit,
        react_config=ReActConfig(max_iters=16, structured_output_grace_iters=3),
    )
    allow_workspace(bot)
    return bot


def build_query_agent(ws):
    return build_agent(minimax(), ws)


if __name__ == "__main__":
    from knowledge.cli import cli

    cli("mondo")
