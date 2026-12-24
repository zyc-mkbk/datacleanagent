"""No external services or clinical data. Exercise all 12 tables and both dictionaries."""

import asyncio
import json
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pandas as pd
import pytest

from . import agent
from . import clean_tables as ct
from . import lab_table
from . import mapping
from .script_workspace import ScriptWorkspace
from .test_autonomous import script_actions, simulate
from .test_table import result as mock_result


@pytest.fixture
def package(tmp_path, monkeypatch):
    for module in (ct, lab_table):
        monkeypatch.setattr(module, "MIN_ADMISSIONS", 2)
    root = tmp_path / "clean"
    dictionary = tmp_path / "dict/hosp/d_labitems.csv.gz"
    (root / "icu").mkdir(parents=True)
    (root / "multimodal").mkdir()
    dictionary.parent.mkdir(parents=True)
    (tmp_path / "dict/icu").mkdir()
    pd.DataFrame([["11", "Glucose", "Urine", "Chemistry"], ["12", "Sodium", "Urine", "Chemistry"],
                  ["13", "Glucose", "Blood", "Chemistry"]],
                 columns="itemid label fluid category".split()).to_csv(dictionary, index=False)
    pd.DataFrame([["33", "Glucose (dipstick)", "chartevents", "Labs"],
                  ["11", "BAD_SAME_ID", "inputevents", "Labs"],
                  ["34", "BAD_OTHER_CATEGORY", "chartevents", "Other"]],
                 columns="itemid label linksto category".split()).to_csv(
                     tmp_path / "dict/icu/d_items.csv.gz", index=False)
    people = pd.DataFrame({"subject_id": [945001, 945002], "hadm_id": [823001, 823002]})
    stay = people.assign(stay_id=[713001, 713002])
    start, at, stop = ("2077-01-03 " + h for h in ("03:00", "04:12", "05:00"))
    for name in ("cohort.csv", "diagnoses.csv", "procedures.csv", "demographics.csv"):
        people.assign(hidden="PRIVATE").to_csv(root / name, index=False)
    people.assign(admittime=start, dischtime=stop).to_csv(root / "admissions.csv", index=False)
    people.assign(starttime=start, stoptime=stop, drug="PRIVATE").to_csv(root / "medications.csv", index=False)
    people.assign(text="Glucose by dipstick. PRIVATE").to_csv(root / ct.NOTES, index=False)
    stay.assign(intime=start, outtime=stop).to_csv(root / "icu/icustays.csv", index=False)
    stay.assign(starttime=start, endtime=stop).to_csv(root / "icu/inputevents.csv", index=False)
    stay.assign(charttime=at).to_csv(root / "icu/outputevents.csv", index=False)
    chart = stay.assign(itemid=33, valuenum=928.74, valueuom="mg/dL", charttime=at)
    pd.concat([chart, chart.assign(itemid=11), chart.assign(itemid=34)]).to_csv(root / ct.CHART, index=False)
    labs = chart.drop(columns="stay_id").assign(itemid=11)
    pd.concat([labs, labs.assign(itemid=12, valuenum=12.5), labs.iloc[:1].assign(
        itemid=13, subject_id=945099, hadm_id=823099)]).to_csv(root / "labs.csv", index=False)
    return ct.CleanTables(root / "labs.csv", dictionary, {"S01": "11"})


def test_all_views_and_inputs(package):
    package.source = {k: agent.digest(p) for k, p in package.source_paths().items()}
    assert len(package.source) == 14
    package.prepare(["S01"])
    assert len(package.view_names) == 15
    assert all(package.read("S01", v) for v in package.view_names)
    assert package.read("S01", ct.CHART) == [{"label": "Glucose (dipstick)"}]
    assert package.read("S01", ct.NOTES)[0]["method_terms"] == ["dipstick"]
    assert package.read("S01", "medications.csv")[0]["units"] == ["mg/dL"]
    with pytest.raises(ValueError):
        package.read("L0001", ct.CHART)
    (package.labs.parent / "cohort.csv").write_text("changed")
    with pytest.raises(ValueError, match="源文件"):
        package.verify_sources()


@pytest.mark.parametrize("column,bad", [("subject_id", 945099), ("stay_id", 713099),
    ("hadm_id", 823099), ("valueuom", "mmol/L"), ("valueuom", ""), ("valuenum", 800),
    ("charttime", "2077-01-03 04:13")])
def test_icu_must_match_one_event_in_enough_different_people(package, column, bad):
    path = package.labs.parent / ct.CHART
    chart = pd.read_csv(path)
    chart.loc[0, column] = bad
    pd.concat([chart] * 4).to_csv(path, index=False)
    package.prepare(["S01"])
    assert not package.read("S01", ct.CHART)
    assert not package.read("S01", ct.ICU_DICT)


def test_ambiguity_counts_even_when_other_item_not_selected(package):
    labs = pd.read_csv(package.labs)
    pd.concat([labs, labs.iloc[:2].assign(itemid=13)]).to_csv(package.labs, index=False)
    package.prepare(["S01"])
    assert not package.read("S01", ct.CHART)
    assert "method_terms" not in package.read("S01", ct.NOTES)[0]


def test_all_tables_script_via_native_tools(package, mac_sandbox):
    package.prepare(["S01"])
    actions = script_actions()
    actions[0][1]["content"] = (
        "from local_tables import read_csv\n"
        f"for v in {package.view_names!r}: print(read_csv(v))\n" + actions[0][1]["content"])
    result, messages = simulate(actions, table=package)
    assert result["table_reads"] == list(package.view_names)
    assert result["scripts"][0]["exit_code"] == 0 and result["verified_code"]
    request = json.dumps(messages)
    assert all(v in json.dumps(messages[0]) for v in package.view_names)
    assert "Glucose (dipstick)" in request and "method_terms" in request
    for canary in ("PRIVATE", "945001", "823002", "713001", "928.74", "2077-01", "BAD_", str(package.labs)):
        assert canary not in request
    assert all("dipstick" not in json.dumps(row) for row in result["api"])


def test_no_freeform_read_or_patient_filters(package):
    ws = ScriptWorkspace(None, package.project("S01"), {}, table=package)
    for bad in ({"view": ct.NOTES, "field": "text"}, {"view": "icu/../labs.csv"},
                {"view": ct.CHART, "stay_id": 713002}, {"view": "reference.csv"}, {"view": ["labs.csv"]}):
        assert asyncio.run(ws.local_query(bad))[0] == 403
    assert not ws.table_reads


def test_offline_multi_table_cli(package, monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "OUT", tmp_path)
    monkeypatch.setattr(ct.CleanTables, "k29", lambda *args: package)
    monkeypatch.setattr(agent, "minimax", lambda: pytest.fail("model called"))
    monkeypatch.setattr(agent, "credentials", lambda: pytest.fail("credentials read"))
    agent.cli(["--all-tables"])
    path, = (tmp_path / "table_checks").glob("*/coverage.json")
    info = json.loads(path.read_text())
    assert info["mode"] == "offline" and set(info["nonempty"]) == set(package.view_names)
    assert info["nonempty"][ct.CHART] == 1
    with pytest.raises(SystemExit):
        agent.cli(["--all-tables", "--online"])


def test_multi_table_batch_and_offline_reuse(package, monkeypatch, tmp_path):
    """Exercise the normal batch entry and source checks without either external API."""
    for module in (agent, mapping):
        monkeypatch.setattr(module, "OUT", tmp_path)
    (tmp_path / "selection.json").write_text("{}")
    monkeypatch.setattr(agent, "digest", lambda p: mapping.digest(tmp_path / "selection.json")
                        if p.name == "selection.json" else mapping.digest(p))
    package.source = {k: mapping.digest(p) for k, p in package.source_paths().items()}
    monkeypatch.setattr(ct.CleanTables, "k29", lambda *args: package)
    monkeypatch.setattr(agent, "credentials", lambda: ("mock", "mock"))
    monkeypatch.setattr(agent, "minimax", lambda: SimpleNamespace(client=SimpleNamespace(close=AsyncMock())))

    async def fake(model, client, key, table):
        assert table is package and table.read(key, ct.CHART)
        return {**mock_result(), "table_reads": ["labs.csv", ct.CHART]}

    monkeypatch.setattr(agent, "decide", fake)
    agent.cli(["--all-tables", "--online", "--pilot"])
    batch, = (tmp_path / "table_runs").iterdir()
    settings = json.loads((batch / "settings.json").read_text())
    assert settings["available_views"] == list(package.view_names)
    assert "clean_tables.py" in settings["sha256"] and settings["source"] == package.source
    stats = mapping.local_export(tmp_path / "reuse", reuse=batch)
    assert stats["attempted"] == 1 and stats["join_valid"]
    (package.labs.parent / ct.NOTES).write_text("changed")
    with pytest.raises(ValueError, match="源文件"):
        mapping.local_export(tmp_path / "stale", reuse=batch)
