"""A fresh native AgentScope session bound to just one source and one public query."""

from importlib import import_module
from typing import Literal

from pydantic import BaseModel, Field

from lib.terminology.runtime import run_structured
from lib.terminology.scripts import ScriptRunner
from . import available
from .budget import Budget


class Decision(BaseModel):
    status: Literal["found", "candidates", "not_found"]
    id: str = Field(default="", max_length=64)


class Workspace(ScriptRunner):
    def __init__(self, resource, term, relations):
        self.payload = dict(resource=resource.name, query=term, relations=relations)
        super().__init__(None, self.payload, table=True)
        self.resource, self.term, self.relations = resource, term, relations
        self.result = None

    async def request(self, url, params):
        return 403, {}

    async def local_query(self, params):
        if not isinstance(params, dict) or set(params) != {"view"} or len(self.table_reads) >= 8:
            return 403, {}
        view = params["view"]
        if view == "entries.csv":
            if self.result is None:
                self.result = await self.resource.query(self.term, relations=self.relations)
            rows = [
                {**r, "version": self.result["version"], "source": self.result["source"]}
                for r in self.result["entries"][:12]
            ]
        elif view == "relations.csv" and self.relations and self.result is not None:
            rows = [self.result["relations"]]
        else:
            return 403, {}
        self.table_reads.append(view)
        return 200, rows


async def ask(resource, term, relations=False, limit=8):
    ws = Workspace(resource, term, relations)
    module_path = available()[resource.name].agent_module
    if not module_path:
        raise ValueError("该资源仅支持词典查询，未注册独立 Agent")
    module = import_module(module_path)
    bot = module.build_query_agent(ws)
    model = bot.model
    budget = Budget(model, limit)
    log = dict(model=model.model, agent=module_path, scripts=ws.runs, request_limit=limit)
    try:
        with budget.session(log, per_item=limit):
            reply = await run_structured(
                bot, log, payload=ws.payload, schema=Decision, skills=module.QUERY_SKILLS,
            )
            log["decision"] = reply.model_dump()
    finally:
        await model.client.close()
    log["key_switches"] = budget.switches
    needed = {"entries.csv", "relations.csv"} if relations else {"entries.csv"}
    used = {v for row in ws.runs if row["exit_code"] == 0 for v in row.get("table_reads", [])}
    data = ws.result
    if data is None or not needed <= used or (module.QUERY_SKILLS and not log.get("skill_read")):
        log.setdefault("error", "missing_tool_evidence")
    elif "decision" in log:
        expected = data["entries"][0]["id"] if data["status"] == "found" else ""
        if reply.status != data["status"] or reply.id != expected:
            log["error"] = "decision_not_supported"
    else:
        log.setdefault("error", "missing_decision")
    return dict(
        resource=resource.name,
        mode="agent",
        status="failed" if "error" in log else "complete",
        result=data,
        audit=log,
        model_requests=budget.used,
    )
