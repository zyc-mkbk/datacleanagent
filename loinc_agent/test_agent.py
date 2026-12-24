"""Offline tests. Both HTTP services are simulated; no accounts or patient data needed."""

import asyncio
import json
from collections import Counter

import httpx
import pandas as pd
import pytest

from . import agent
from . import script_agent
from . import main
from . import postcheck
from . import report
from .tools import LookupErrorLOINC, LOOKUP, SEARCH, candidates, definition

CODE = "2350-7"
NAME = "Glucose [Mass/volume] in Urine"
PROJECT = dict(item="S01", label="Glucose", fluid="Urine", category="Chemistry",
               unit="mg/dL", ambiguous=True)
LAB = {"project": PROJECT, "context": {"units": ["mg/dL"], "related_categories": ["Chemistry"]},
       "itemid": "LOCAL_IDENTIFIER", "unit_counts": {"mg/dL": 12345678}}


def official(request):
    assert str(request.url).split("?")[0] in {SEARCH, LOOKUP}
    if request.url.host == "loinc.regenstrief.org":
        assert request.url.params["query"] == "Glucose"
        return httpx.Response(200, json={"ResponseSummary": {"LoincVersion": "2.83", "RecordsFound": 1},
                                      "Results": [{"LOINC_NUM": CODE, "LONG_COMMON_NAME": NAME, "STATUS": "ACTIVE"}]})
    assert request.headers["Accept"] == "application/fhir+json"
    assert request.url.params["code"] == CODE and request.url.params["version"] == "2.83"
    axes = dict(COMPONENT="Glucose", SYSTEM="Urine", PROPERTY="MCnc", SCALE_TYP="Qn",
                TIME_ASPCT="Pt", STATUS="ACTIVE")
    fields = [{"name": "display", "valueString": NAME}, {"name": "version", "valueString": "2.83"}]
    fields += [{"name": "property", "part": [{"name": "code", "valueCode": k},
                                           {"name": "value", "valueString": v}]} for k, v in axes.items()]
    return httpx.Response(200, json={"resourceType": "Parameters", "parameter": fields})


def test_script_and_old_entry_share_one_native_agent():
    assert agent.decide is script_agent.decide is main.decide
    assert agent.build_agent is script_agent.build_agent
    assert agent.NATIVE == {"TaskCreate", "TaskList", "TaskGet", "TaskUpdate", "Skill",
                            "Bash", "Read", "Write", "Edit", "Glob", "Grep", "GenerateStructuredOutput"}


@pytest.mark.parametrize("args", [["demo"], ["demo", "--workspace"], ["T13", "T14"], ["--pilot"]])
def test_cli_aliases_run_scripts(monkeypatch, args):
    called = []

    async def capture(keys):
        called.extend(keys)

    monkeypatch.setattr(agent, "run", capture)
    script_agent.cli(args)
    expected = [f"T{i:02d}" for i in range(1, 31)] if "--pilot" in args else [a for a in args if a != "--workspace"]
    assert called == expected


@pytest.mark.parametrize("status", [401, 403, 429, 500, 302])
def test_failure_is_not_an_empty_match(status):
    def respond(request):
        return httpx.Response(status, text="SECRET_TOKEN", headers={"Location": "https://other.invalid"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
            ws = agent.ScriptWorkspace(c, *agent.project_data(LAB))
            code, result = await ws.request(SEARCH, {"query": "Glucose"})
            assert code == 502 and "SECRET_TOKEN" not in str(result)
            assert ws.requests[0]["http"] == status and not ws.searches and not ws.cache

    asyncio.run(run())


def test_bad_responses_fail_closed():
    assert candidates({"Results": []}) == []
    for data in (None, {}, {"Results": [{"LOINC_NUM": "invented"}]}):
        with pytest.raises(LookupErrorLOINC):
            candidates(data)
    with pytest.raises(LookupErrorLOINC):
        definition({"resourceType": "OperationOutcome"}, CODE)


def test_translated_specimen_warning_preserves_original():
    r = {"reason": "富血小板血浆", "checked": {"test": {"display": "INR in Platelet poor plasma"}}}
    assert "贫血小板血浆" in report.explanation(r)
    assert r["reason"] == "富血小板血浆"


def audit_result():
    return dict(decision=dict(status="mapped", code=CODE, missing=""),
                api_errors=[], skill_read=True, context_used=True, verified_code=CODE,
                searches={"Glucose": [{"code": CODE, "status": "ACTIVE"}]},
                definitions={CODE: definition(official(httpx.Request(
                    "GET", LOOKUP, params={"code": CODE, "version": "2.83"},
                    headers={"Accept": "application/fhir+json"})).json(), CODE)},
                scripts=[{"exit_code": 0}])


def test_host_checks():
    r = audit_result()
    assert main.adjudicate(LAB, r)[0] == "mapped"
    for k in ("skill_read", "context_used", "searches", "scripts"):
        assert main.adjudicate(LAB, {**r, k: []})[0] == "failed"
    assert main.adjudicate(LAB, {**r, "verified_code": ""})[0] == "review"
    r["definitions"][CODE].pop("COMPONENT")
    assert main.adjudicate(LAB, r)[0] == "review"


def test_blood_alone_cannot_resolve_specimen():
    lab = {**LAB, "project": {**PROJECT, "fluid": "Blood"}}
    r = audit_result()
    r["definitions"] = {code: dict(r["definitions"][CODE], code=code, SYSTEM=system)
                        for code, system in [("2339-0", "Bld"), ("2345-7", "Ser/Plas")]}
    for code in r["definitions"]:
        r["verified_code"] = r["decision"]["code"] = code
        assert main.adjudicate(lab, r)[0] == "review"


@pytest.mark.parametrize("failure", ["timeout", "version", "empty"])
def test_transport_version_and_no_hits_are_distinct(failure):
    def respond(request):
        if failure == "timeout":
            raise httpx.ReadTimeout("redacted")
        return httpx.Response(200, json={"Results": [], "ResponseSummary": {
            "LoincVersion": "2.80" if failure == "version" else "2.83", "RecordsFound": 0}})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as c:
            ws = agent.ScriptWorkspace(c, *agent.project_data(LAB))
            ws.version = "2.83"
            status, reply = await ws.request(SEARCH, {"query": "Glucose"})
            assert "redacted" not in str(reply)
            if failure == "empty":
                assert status == 200 and reply["Results"] == [] and ws.searches == {"Glucose": {}}
            else:
                assert status == 502 and not ws.searches and not ws.cache

    asyncio.run(run())


def test_select_without_results_or_reference(tmp_path):
    rows, terms = [], []
    for i in range(30):
        label = f"Pair{i//2}" if i < 10 else f"Term{i}"
        fluid = "Urine" if i % 2 else "Blood"
        terms.append([str(i), label, fluid, "Chemistry", "DO_NOT_USE"])
        units = ["mg/dL"] if i < 20 else (["mg/dL", ""] if i < 25 else [""])
        for unit in units:
            rows.append([str(i), "123456789", "2002-01-01 01:02:03", unit, "PRIVATE_VALUE"])
    labs, dic = tmp_path / "labs.csv", tmp_path / "terms.csv"
    pd.DataFrame(terms, columns="itemid label fluid category loinc_code".split()).to_csv(dic, index=False)
    pd.DataFrame(rows, columns="itemid hadm_id charttime valueuom valuenum".split()).to_csv(labs, index=False)
    before = report.sha(labs)
    sample = main.prepare(labs, dic)
    assert report.sha(labs) == before and sample == main.prepare(labs, dic)
    assert Counter(l["group"] for l in sample["pilot"]) == {"常见": 10, "同名": 10, "单位": 10}
    assert all(k not in json.dumps(sample) for k in ("PRIVATE_VALUE", "123456789", "2002-01-01", "DO_NOT_USE"))
    assert len({l["itemid"] for l in sample["pilot"]}) == 30
    assert all(l["co_test_counts"]["Chemistry"] == 29 for l in sample["pilot"])


def test_lock_and_cost(tmp_path):
    data = tmp_path / "result.txt"
    data.write_text("a")
    report.write(tmp_path / "locked.json", {"sha256": {data.name: report.sha(data)}})
    report.verify(tmp_path)
    data.write_text("b")
    with pytest.raises(ValueError):
        report.verify(tmp_path)
    assert report.cost(None) is None
    assert report.cost(dict(input_tokens=10000, cache_input_tokens=5000, output_tokens=1000)) == 0.021


def test_report_accepts_locked_and_new_http_traces_without_counting_refusals():
    entry = dict(model_requests=2, seconds=1, usage=None,
                 api=[{"cache": False}, {"cache": True}, {"action": "blocked"},
                      {"cached": True}, {"cached": False}])
    counts = report.counts([entry])
    assert counts["loinc_requests"] == counts["cache_hits"] == 2


def test_new_selection_is_available_before_the_first_batch_run(tmp_path, monkeypatch):
    raw = tmp_path / "input"
    raw.write_text("synthetic")
    for module in (agent, main):
        monkeypatch.setattr(module, "OUT", tmp_path)
    monkeypatch.setattr(main, "LABS", raw)
    monkeypatch.setattr(main, "DICTIONARY", raw)
    monkeypatch.setattr(main, "prepare", lambda: {"pilot": [dict(LAB, rows=1)]})
    main.select()
    assert agent.load_item("S01")["project"] == PROJECT
    (tmp_path / "selection.json").write_text("{}")
    with pytest.raises(SystemExit, match="校验失败"):
        agent.load_item("S01")


def test_postcheck_does_not_read_accounts_without_a_lock(tmp_path, monkeypatch):
    monkeypatch.setattr(postcheck, "RUN", tmp_path)
    monkeypatch.setattr(postcheck, "credentials", lambda: pytest.fail("auth before lock"))
    with pytest.raises(FileNotFoundError):
        asyncio.run(postcheck.audit())


def test_postcheck_flags_unseen_serum_candidate_without_editing():
    common = dict(COMPONENT="Glucose", PROPERTY="MCnc", TIME_ASPCT="Pt", SCALE_TYP="Qn", STATUS="ACTIVE")
    original = {"code": "2339-0", "searches": {"Glucose Blood": []},
                "checked": {"2339-0": {**common, "SYSTEM": "Bld"}}}
    saved = json.dumps(original)

    class Fake:
        async def query(self, action, name):
            if action == "search":
                assert name == "Glucose"
                return [{"code": "2345-7", "name": "Glucose [Mass/volume] in Serum or Plasma"}]
            assert name == "2345-7"
            return {**common, "SYSTEM": "Ser/Plas"}

    out = asyncio.run(postcheck.supplementary(Fake(), {**PROJECT, "fluid": "Blood"}, original))
    assert list(out["specimen_alternatives"]) == ["2345-7"]
    assert not out["searched_name_only"] and saved == json.dumps(original)


def test_offline_report_requires_complete_set_and_locks_only_once(tmp_path):
    run = tmp_path / "output/pilot"
    (run / "evidence").mkdir(parents=True)
    selection = run.parent / "selection.json"
    sample = [{"project": {**PROJECT, "item": f"T{i+1:02d}"}, "context": LAB["context"],
               "group": ["常见", "同名", "单位"][i // 10], "itemid": str(i), "unit_counts": {"mg/dL": 1},
               "rows": 1} for i in range(30)]
    report.write(selection, {"pilot": sample, "items": 30, "records": 30})
    report.write(run / "run.json", {"sha256": {"output/selection.json": report.sha(selection)},
                                    "version": "2.83", "model": "offline"})
    with pytest.raises(ValueError, match="0/30"):
        report.finish(run)
    assert not (run / "locked.json").exists()
    for lab in sample:
        key = lab["project"]["item"]
        report.write(run / "evidence" / f"{key}.json", dict(
            item=key, status="review", code="", name="", proposal={"status": "review", "code": ""},
            reason="=2+2", missing="缺少标本信息", context_effect="未消歧", context=lab["context"],
            context_used=True, guard="", skill_read=True, searches={"Glucose": []}, checked={},
            calls=[], api=[], api_errors=[], usage={"input_tokens": 3, "output_tokens": 1, "cache_input_tokens": 0},
            model_requests=1, seconds=1))
    summary = report.finish(run)
    assert summary == report.finish(run)
    assert summary["statuses"]["review"] == 30 and summary["pilot_usage"]["model_requests"] == 30
    assert "'=2+2" in (run / "mapping.csv").read_text()
    (run / "mapping.csv").write_text("changed")
    with pytest.raises(ValueError, match="锁定结果发生变化"):
        report.finish(run)
