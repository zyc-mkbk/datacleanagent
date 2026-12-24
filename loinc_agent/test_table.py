"""No clinical files or credentials. Canary values must stay outside both HTTP clients."""

import asyncio
import json

import pandas as pd
import pytest

from . import agent
from . import lab_table
from . import mapping
from .report import read
from .script_workspace import ScriptWorkspace
from .test_agent import CODE
from .test_autonomous import script_actions, simulate


@pytest.fixture
def small(tmp_path, monkeypatch):
    labs, dictionary = tmp_path / "labs.csv", tmp_path / "terms.csv"
    dictionary.write_text("itemid,label,fluid,category\n"
                          "LOCAL_IDENTIFIER,Glucose,Urine,Chemistry\n2,Glucose,Blood,Blood Gas\n"
                          "3,Sodium,Urine,Chemistry\n4,SecretRare,Urine,Chemistry\n")
    labs.write_text("subject_id,hadm_id,itemid,charttime,valuenum,valueuom\n"
                    "PERSON_42,12345678,LOCAL_IDENTIFIER,2077-10-10 01:24,9977.16,mg/dL\n"
                    "PERSON_42,12345678,3,2077-10-10 01:24,9977.16,mmol/L\n"
                    "PERSON_42,12345678,4,2077-10-10 01:24,9977.16,hospital_secret\n"
                    "PERSON_42,12345678,4,2077-10-10 01:24,9977.16,hospital_secret\n"
                    "PERSON_42,12345678,4,2077-10-10 01:25,9977.16,hospital_secret\n"
                    "PERSON_43,77777777,LOCAL_IDENTIFIER,2077-10-10 01:24,9977.16,mg/dL\n"
                    "PERSON_43,77777777,3,2077-10-10 01:24,9977.16,mmol/L\n"
                    "PERSON_44,33333333,2,2077-10-10 01:24,9977.16,mg/dL\n"
                    "PERSON_45,,4,bad_timestamp,9977.16,\n")
    monkeypatch.setattr(lab_table, "MIN_ADMISSIONS", 2)
    return lab_table.LabTable(labs, dictionary, {"S01": "LOCAL_IDENTIFIER"})


def test_local_views_are_scoped(small):
    assert set(small.project("S01")) == {"item", "label", "fluid", "category"}
    assert small.read("S01", "labs.csv") == [{"valueuom": "mg/dL"}]
    assert small.units("L0003") == ["", "[unknown]"]
    assert "coindex" not in small.__dict__
    names = small.read("S01", "d_labitems.csv")
    assert len(names) == 2 and [x["fluid"] for x in names if x["target"]] == ["Urine"]
    assert small.read("S01", "co_tests.csv") == [dict(label="Sodium", fluid="Urine", category="Chemistry")]
    with pytest.raises(ValueError):
        small.read("S01", "../../secret.csv")


def test_table_does_not_add_an_agent_tool_or_reveal_events(small, mac_sandbox):
    actions = script_actions()
    actions[0][1]["content"] = (
        "from local_tables import read_csv\n"
        "for name in ('labs.csv','d_labitems.csv','co_tests.csv'): print(read_csv(name))\n"
        "try: print(read_csv('../secret.csv'))\n"
        "except RuntimeError: print('denied')\n" + actions[0][1]["content"])
    r, messages = simulate(actions, table=small)
    assert r["table_reads"] == ["labs.csv", "d_labitems.csv", "co_tests.csv"]
    assert r["scripts"][0]["table_reads"] == r["table_reads"]
    assert r["verified_code"] == CODE and set(r["tools"]) == agent.NATIVE
    assert len(r["api"]) == 2 and all(e["http"] == 200 for e in r["api"])
    request = json.dumps(messages)
    for value in ("9977.16", "PERSON_", "77777777", "2077-10-10", "SecretRare", "hospital_secret",
                  "LOCAL_IDENTIFIER", "12345678", str(small.labs)):
        assert value not in request
    assert "Sodium" in request and "denied" in request
    assert "mg/dL" not in json.dumps(messages[0]) and "mg/dL" in request
    assert r["searches"]["Glucose"][0]["code"] == CODE


def test_local_wire_is_not_a_general_query_interface(small):
    ws = ScriptWorkspace(None, small.project("S01"), {}, table=small)
    assert list(ws.inputs) == ["/work/item.json"]
    for params in ({"view": "labs.csv", "itemid": "4"}, {"view": "labs.csv/.."}, {"view": "reference"},
                   {"view": "valuenum"}, None, ["labs.csv"]):
        assert asyncio.run(ws.local_query(params))[0] == 403
    assert not ws.table_reads and not ws.requests
    assert asyncio.run(ScriptWorkspace(None, small.project("S01"), {}).local_query({"view":"labs.csv"}))[0] == 403


def result():
    definition = dict(version="2.83", code=CODE, display="Glucose", STATUS="ACTIVE",
                      SYSTEM="Urine", COMPONENT="Glucose", PROPERTY="MCnc", SCALE_TYP="Qn", TIME_ASPCT="Pt")
    return dict(item="S01", version="2.83", decision=dict(status="mapped", code=CODE, reason="=CANARY()"),
                verified_code=CODE, definitions={CODE: definition}, table_reads=["labs.csv"],
                scripts=[{"exit_code": 0}], api=[dict(action="search", http=200),
                                               dict(action="lookup", params=dict(code=CODE), http=200)])


def test_mapping_join_and_export_are_fail_closed(tmp_path, monkeypatch, small):
    monkeypatch.setattr(mapping, "OUT", tmp_path)
    path = tmp_path / "selection.json"
    path.write_text("{}")
    run, dest = tmp_path / "run", tmp_path / "output"
    settings = dict(items=["S01"], mode="table", source=small.source,
                    sha256={"output/selection.json": agent.digest(path)})
    agent.save(run / "settings.json", settings)
    agent.save(run / "S01.json", result())
    before = agent.digest(small.labs)
    stats = mapping.export(small, run, dest)
    assert stats["statuses"] == {"suggested": 1, "not_run": 3}
    assert stats["records_by_status"] == {"suggested": 2, "not_run": 7}
    assert before == agent.digest(small.labs)
    frame = pd.read_csv(dest / "mapping.csv", keep_default_na=False, dtype=str)
    assert len(frame) == 4 and len(frame[frame.label == "Glucose"]) == 2
    assert frame.iloc[0].loinc_code == CODE and frame.iloc[0].evidence == "'=CANARY()"
    assert frame.iloc[1:].loinc_code.eq("").all()
    assert all(agent.digest(dest / f) == v for f, v in read(dest / "locked.json")["sha256"].items())
    with pytest.raises(FileExistsError):
        mapping.export(small, run, dest)
    bad = tmp_path / "duplicate.csv"
    pd.concat([frame, frame.iloc[:1]]).to_csv(bad, index=False)
    with pytest.raises(pd.errors.MergeError):
        mapping.validate_join(small, bad)
    agent.save(run / "S01.json", {**result(), "item": "S02"})
    with pytest.raises(ValueError):
        mapping.export(small, run, tmp_path / "bad")


@pytest.mark.parametrize("change,expected", [
    ({"decision": None}, "failed"), ({"api": []}, "failed"), ({"verified_code": ""}, "review"),
    ({"table_reads": []}, "review"), ({"decision": {"status": "unmatched", "code": ""}}, "unmatched"),
    ({"decision": {"status": "review", "code": ""}}, "review"),
])
def test_no_silent_promotion(small, change, expected):
    row = mapping.make_row(small, "S01", {**result(), **change})
    assert row["status"] == expected and not row["loinc_code"]


def test_unverified_table_cannot_be_substituted(small, monkeypatch):
    monkeypatch.setattr(lab_table, "frozen_selection", lambda: {"source_sha256": {}})
    with pytest.raises(ValueError, match="固定选样"):
        lab_table.LabTable.k29(small.labs, small.dictionary)


def test_table_default_works_without_a_pilot_model_or_account(small, monkeypatch, tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("local index used a model, account or existing summary")
    monkeypatch.setattr(agent, "credentials", forbidden)
    monkeypatch.setattr(agent, "minimax", forbidden)
    monkeypatch.setattr(lab_table, "frozen_selection", forbidden)
    monkeypatch.setattr(agent, "OUT", tmp_path)
    agent.cli(["--table", "--labs", str(small.labs), "--dictionary", str(small.dictionary)])
    bundle, = (tmp_path / "table_exports").iterdir()
    assert read(bundle / "summary.json")["statuses"] == {"not_run": 4}
    assert mapping.validate_join(small, bundle / "mapping.csv") == {"not_run": 9}
    assert not (bundle / "evidence").exists()
    assert all(needle not in (bundle / "mapping.csv").read_text()
               for needle in ["PERSON_", "2077-10-10", "hospital_secret", "9977.16"])
    with pytest.raises(SystemExit):
        agent.cli(["--table", "--pilot"])


def test_batch_table_entry_and_strict_resume(small, monkeypatch, tmp_path):
    from types import SimpleNamespace
    from unittest.mock import AsyncMock
    for module in (agent, mapping):
        monkeypatch.setattr(module, "OUT", tmp_path)
    (tmp_path / "selection.json").write_text("{}")
    monkeypatch.setattr(agent, "digest", lambda p: mapping.digest(tmp_path / "selection.json") if
                        p.name == "selection.json" else mapping.digest(p))
    monkeypatch.setattr(agent, "credentials", lambda: ("mock", "mock"))
    monkeypatch.setattr(agent, "minimax", lambda: SimpleNamespace(client=SimpleNamespace(close=AsyncMock())))
    seen = []
    async def fake(model, client, key, table):
        assert key == "S01" and table is small
        seen.append(key)
        if len(seen) == 1:
            return {**result(), "decision": None, "failure": "TimeoutError"}
        return result()
    monkeypatch.setattr(agent, "decide", fake)
    with pytest.raises(SystemExit, match="已保留"):
        asyncio.run(agent.run(["S01"], table=small))
    folder, = (tmp_path / "table_runs").iterdir()
    assert not (folder / "export").exists()
    asyncio.run(agent.run(["S01"], table=small, resume=folder))
    assert len(list((folder / "attempts").glob("*.json"))) == 1
    assert read(folder / "export/summary.json")["catalogue_verified"] == 1
    with pytest.raises(SystemExit, match="仅能续跑"):
        asyncio.run(agent.run(["S01"], table=small, resume=folder))
    assert seen == ["S01", "S01"]
