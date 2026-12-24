"""Reproducible interface smoke test. Public terms only, no LLM or patient data."""

import json

from . import available, Resource
from .tools import as_tool


async def check(include_remote=False):
    checks = {}
    for name, spec in available().items():
        row = checks[name] = {"query": spec.demo, "mode": "service" if spec.remote else "local"}
        if spec.remote and not include_remote:
            row["status"] = "skipped"
            continue
        try:
            resource = Resource(name)
            tool = as_tool(resource, spec.demo, relations=True)
            row["tool"] = tool.name
            reply = await tool()
            if str(reply.state) != "success":
                raise ValueError("tool")
            data = json.loads(reply.content[0].text)
            entries = data["entries"]
            if not (
                data["resource"] == name
                and data["query"] == spec.demo
                and data["status"] == "found"
                and len(entries) == 1
                and entries[0]["id"]
                and entries[0]["name"]
                and data["source"]
                and data["version"]
            ):
                raise ValueError("no_single_record")
            row.update(
                status="connected",
                entry=entries[0],
                version=data["version"],
                source=data["source"],
                relations=list(data["relations"]),
            )
        except (Exception, SystemExit) as exc:
            row.update(status="failed", error=type(exc).__name__)
    return {
        "status": "failed"
        if any(c["status"] == "failed" for c in checks.values())
        else "partial"
        if any(c["status"] == "skipped" for c in checks.values())
        else "complete",
        "checks": checks,
        "model_requests": 0,
        "scope": "public_terminology_lookup_via_agentscope_tools",
    }
