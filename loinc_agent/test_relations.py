"""Offline contract tests for the one post-mapping tool. No patient data or API keys."""

import asyncio
import json
from contextlib import closing
from types import SimpleNamespace

import httpx
import pytest
from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel

from . import agent
from . import knowledge
from . import mapping
from . import report
from .relations import SYSTEM, PAGE_SIZE, Relations, open_cache, LookupErrorLOINC
from .test_table import small, result as fake_alignment


CODE, PART, PANEL = "2345-7", "LP14635-4", "24321-2"


def term(code=CODE, version="2.83", status="ACTIVE"):
    def prop(name, target, system=SYSTEM):
        return dict(name="property", part=[dict(name="code", valueCode=name),
                    dict(name="value", valueCoding=dict(system=system, code=target, display="test"))])
    fields = [dict(name="code", valueCode=code), dict(name="version", valueString=version),
              dict(name="display", valueString="Glucose")]
    if status:
        fields.append(dict(name="property", part=[dict(name="code", valueCode="STATUS"),
                                                  dict(name="value", valueString=status)]))
    if code == CODE:
        fields += [prop("COMPONENT", PART), prop("COMPONENT", PART), prop("SYSTEM", "LP7576-4"),
                   prop("COMPONENT", "LP9999-1", "http://invalid.test"), prop("parent", "LG49881-2")]
    else:
        fields += [prop("child", f"LP{i}-4") for i in range(100, 116)]
    return dict(resourceType="Parameters", parameter=fields)


def questionnaire():
    return dict(resourceType="Bundle", entry=[dict(resource=dict(
        resourceType="Questionnaire", version="2.83", url=f"{SYSTEM}/q/{PANEL}", status="draft",
        title="Example panel", code=[dict(system=SYSTEM, code=PANEL)],
        item=[dict(code=[dict(system=SYSTEM, code="24326-1")],
                   item=[dict(code=[dict(system=SYSTEM, code=CODE)])])]))])


def respond(request):
    assert request.url.host == "fhir.loinc.org" and request.url.params["version"] in ("2.83", "2.82")
    if request.url.path == "/Questionnaire/":
        return httpx.Response(200, json=questionnaire())
    code = request.url.params["code"]
    return httpx.Response(200, json=term(code, status=None if code == PART else "ACTIVE"))


def test_scope_evidence_paging_and_reuse(tmp_path):
    async def run():
        path = tmp_path / "relations.sqlite3"
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
            with closing(open_cache(path)) as db:
                s = Relations(client, db, CODE, "2.83")
                with pytest.raises(LookupErrorLOINC):
                    await s.query(["child"], part_code=PART)
                result = await s.query(["component", "system", "method", "component"])
                assert len(result) == 3 and s.http_calls == 1
                assert result[0]["targets"] == [{"code": PART, "name": "test"}]
                assert result[2]["targets"] == [] and result[2]["total"] == 0
                assert result[0]["source"]["version"] == "2.83"
                assert all("sha256" not in v for v, in db.execute("SELECT evidence FROM pages"))
                # Simulate the previous cache format for the subsequent cache-hit test.
                with db:
                    db.execute("UPDATE pages SET evidence=json_set(evidence, '$.source.sha256', 'old')")

                assert result[0]["source"]["url"].startswith("https://fhir.loinc.org/CodeSystem/$lookup?")
                first, = await s.query(["child"], part_code=PART)
                rest, = await s.query(["child"], part_code=PART, page=1)
                assert first["more"] and len(first["targets"]) == PAGE_SIZE and not rest["more"]
                assert first["source"]["subject_status"] == "not_provided"
                assert len({x["code"] for x in first["targets"] + rest["targets"]}) == 16
                with pytest.raises(LookupErrorLOINC):
                    await s.query(["child"], part_code=rest["targets"][0]["code"])
                assert s.http_calls == 2
            with closing(open_cache(path)) as db:
                s = Relations(client, db, CODE, "2.83")
                assert await s.query(["component"]) == result[:1]
                await s.query(["child"], part_code=PART)
                assert s.http_calls == 0 and sum(c["cache_hits"] for c in s.calls) == 2
                assert db.execute("SELECT count(*) FROM pages").fetchone()[0] == 5
                other = Relations(client, db, CODE, "2.82")
                assert "error" in (await other.query(["component"]))[0]
                assert other.http_calls == 1
    # Return 2.83 even for the last 2.82 request, simulating a version error.
    asyncio.run(run())


def test_panel_paths_and_absent_membership(tmp_path):
    async def run():
        with closing(open_cache(tmp_path / "db")) as db:
            async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as client:
                s = Relations(client, db, CODE, "2.83")
                with pytest.raises(LookupErrorLOINC):
                    await s.query(["member_of_panel"], panel_code="../../x")
                assert s.http_calls == 0
                r, = await s.query(["member_of_panel"], panel_code=PANEL)
                assert r["targets"][0]["path"] == [PANEL, "24326-1", CODE]
                assert r["targets"][0]["questionnaire_status"] == "draft"
                other = Relations(client, db, "2350-7", "2.83")
                r, = await other.query(["member_of_panel"], panel_code=PANEL)
                assert r["targets"] == [] and r["checked_panel"] == PANEL
                r, = await s.query(["member_of_panel"], panel_code="24323-8")
                assert r["error"] == "panel_mismatch"
    asyncio.run(run())


@pytest.mark.parametrize("bad", [term(status=None), term(status="DEPRECATED"), term(code="2350-7"),
                                  term(version="2.82"), {"resourceType": "OperationOutcome"}])
def test_bad_responses_are_not_cached(tmp_path, bad):
    async def run():
        with closing(open_cache(tmp_path / "db")) as db:
            async with httpx.AsyncClient(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=bad))) as c:
                s = Relations(c, db, CODE, "2.83")
                assert all("error" in row for row in await s.query(["component", "parent"]))
                assert s.http_calls == 1 and not db.execute("SELECT * FROM pages").fetchall()
    asyncio.run(run())


def sample(export):
    rows = []
    for key in ["T01", "T02", "T03"]:
        rows.append(dict(item=key, catalog_verified=int(key != "T03"), status="review",
                         proposed_code=CODE, loinc_version="2.83", evidence="PRIVATE_SENTINEL"))
        agent.save(export / "evidence" / (key + ".json"), dict(
            item=key, version="2.83", verified_code=CODE, decision=dict(status="mapped", code=CODE),
            definitions={CODE: dict(code=CODE, display="Glucose", version="2.83", STATUS="ACTIVE")}))
    report.table(export / "processed.csv", rows, rows[0])
    report.write(export / "locked.json", {"sha256": {str(p.relative_to(export)): report.sha(p)
                 for p in export.rglob("*") if p.is_file()}})


def test_native_agent_cli_uses_only_knowledge_tool_and_preserves_mapping(tmp_path, monkeypatch):
    export = tmp_path / "batch/export"
    sample(export)
    lock = report.verify(export)
    monkeypatch.setattr(agent, "OUT", tmp_path / "out")
    monkeypatch.setattr(agent, "credentials", lambda: ("fake", "TEST_PASSWORD"))
    monkeypatch.setattr(agent, "decide", lambda *a: pytest.fail("alignment must not be rerun"))
    original = httpx.AsyncClient
    seen = []

    def mock_model(request):
        body = json.loads(request.content)
        assert all(s not in request.content.decode() for s in ("T01", "T02", "PRIVATE_SENTINEL", "TEST_PASSWORD"))
        assert [t["function"]["name"] for t in body["tools"]] == ["query_loinc_relations"]
        seen.append(body)
        msg = dict(role="assistant", content="done")
        if len(seen) == 1:
            args = dict(relations='["component","system"]', page="0")
            call = dict(id="c1", type="function", function=dict(name="query_loinc_relations",
                                                                arguments=json.dumps(args)))
            msg.update(tool_calls=[call], content=None)
        return httpx.Response(200, json=dict(id="t", object="chat.completion", model="mock", created=1,
            choices=[dict(index=0, message=msg, finish_reason="tool_calls" if len(seen) == 1 else "stop")],
            usage=dict(prompt_tokens=7, completion_tokens=2, total_tokens=9)))

    def model():
        return OpenAIChatModel(model="mock", stream=False, max_retries=0,
            credential=OpenAICredential(api_key="fake", base_url="https://model.invalid/v1"),
            client_kwargs={"http_client": original(transport=httpx.MockTransport(mock_model)), "max_retries": 0})

    monkeypatch.setattr(agent, "minimax", model)
    monkeypatch.setattr(knowledge, "httpx", SimpleNamespace(
        AsyncClient=lambda **kw: original(transport=httpx.MockTransport(respond), **kw)))
    args = ["--relations", "--reuse", str(export.parent), "T01", "T02", "T03"]
    with pytest.raises(SystemExit):
        agent.cli(args)
    agent.cli([*args, "--online"])
    assert len(seen) == 2 and PART in json.dumps(seen[1])
    path, = (agent.OUT / "knowledge").glob("*/index.json")
    assert len(report.read(path)["terms"]) == 1
    for key in ("T01", "T02"):
        item = knowledge.evidence(path.parent, key)
        assert item["mapping_status"] == "review" and len(item["relations"]) == 2
    assert knowledge.evidence(path.parent, "T03")["status"] == "skipped"
    assert report.verify(export) == lock
    (export / "processed.csv").write_text("changed")
    with pytest.raises(ValueError, match="锁定结果"):
        knowledge.aligned_terms(export, ["T01"])


def test_new_alignment_is_locked_before_optional_stage(small, tmp_path, monkeypatch):
    from unittest.mock import AsyncMock
    for module in (agent, mapping):
        monkeypatch.setattr(module, "OUT", tmp_path)
    (tmp_path / "selection.json").write_text("{}")
    monkeypatch.setattr(agent, "digest", lambda p: mapping.digest(tmp_path / "selection.json")
                        if p.name == "selection.json" else mapping.digest(p))
    monkeypatch.setattr(agent, "credentials", lambda: ("mock", "fake"))
    monkeypatch.setattr(agent, "minimax", lambda: SimpleNamespace(client=SimpleNamespace(close=AsyncMock())))
    monkeypatch.setattr(agent, "decide", AsyncMock(return_value=fake_alignment()))
    called = []

    async def check(export, keys):
        entries, terms = knowledge.aligned_terms(export, keys)
        assert "processed.csv" in report.verify(export)["sha256"]
        assert entries["S01"]["term"] in terms
        called.append(export)

    monkeypatch.setattr(agent, "enrich_export", check)
    asyncio.run(agent.run(["S01"], table=small, relations=True))
    assert len(called) == 1


def test_empty_mapping_does_not_open_any_clients(tmp_path):
    export = tmp_path / "export"
    sample(export)
    def forbidden():
        pytest.fail("no model or credentials needed")
    out = asyncio.run(knowledge.enrich(export, ["T03"], tmp_path / "knowledge", forbidden, forbidden, agent.save))
    assert knowledge.evidence(out, "T03")["status"] == "skipped"
