"""Synthetic tables and mock transports only. No clinical data, network, or project credentials."""

import asyncio
import gzip
import json

import pytest

import knowledge
from knowledge import Resource, cli, batch, check
from knowledge.tools import as_tool


@pytest.fixture
def books(monkeypatch):
    from icd_agent import connector as agent

    records = {
        "9": {
            "0010": ["001.0", "Synthetic syndrome"],
            "51881": ["518.81", "Acute respiratory failure"],
            "E1234": ["E123.4", "Legacy entry"],
        },
        "10": {
            "I49": ["I49", "Other cardiac arrhythmias", False],
            "I4901": ["I49.01", "Ventricular fibrillation", True],
            "E1234": ["E12.34", "Modern entry", True],
            "Z888": ["Z88.8", "Synthetic syndrome", True],
        },
    }
    monkeypatch.setattr(agent, "load", lambda version: records[version])
    return records


@pytest.fixture
def disease(monkeypatch):
    from mondo_agent import connector as agent
    from mondo_agent.ontology import BASE, DISEASE

    def node(code, name, alias=None):
        inf = {"id": BASE + code.replace(":", "_"), "lbl": name, "type": "CLASS"}
        if alias:
            inf["meta"] = {"synonyms": [{"pred": "hasExactSynonym", "val": alias}]}
        return inf

    root = node(DISEASE, "disease")
    one = node("MONDO:0000190", "ventricular fibrillation", "VF")
    graph = {"nodes": [root, one], "edges": [{"sub": one["id"], "pred": "is_a", "obj": root["id"]}]}
    monkeypatch.setattr(agent, "read_snapshot", lambda: graph)
    return graph


def test_independent_icd_does_not_load_mondo_or_clinical_sources(books, monkeypatch):
    from mondo_agent import connector as other

    monkeypatch.setattr(other, "read_snapshot", lambda: pytest.fail("unexpected MONDO dependency"))
    r = Resource("icd")
    for term in ("I49.01", "I4901", "ventricular fibrillation"):
        hit = asyncio.run(r.query(term, relations=True))
        assert hit["entries"][0]["id"] == "I49.01" and hit["relations"]["category"]["id"] == "I49"
        assert "mondo" not in json.dumps(hit).lower()
    for term in ("I490.1", "I.4901", "001.000", "E12.34."):
        assert asyncio.run(r.query(term))["status"] == "not_found"
    assert asyncio.run(r.query("0010"))["entries"][0]["id"] == "001.0"
    for value in ("Synthetic syndrome", "E1234"):
        result = asyncio.run(r.query(value, relations=True))
        assert result["status"] == "candidates" and result["relations"] == {}
    assert asyncio.run(Resource("icd", version=10).query("E1234"))["entries"][0]["id"] == "E12.34"
    assert asyncio.run(Resource("icd", version=9).query("E1234"))["entries"][0]["id"] == "E123.4"


def test_independent_mondo_does_not_load_icd_or_clinical_sources(disease, monkeypatch):
    from icd_agent import connector as other

    monkeypatch.setattr(other, "load", lambda version: pytest.fail("unexpected ICD dependency"))
    r = Resource("mondo")
    for term in ["VentRiCular fibrillation", "MONDO:0000190", "VF"]:
        hit = asyncio.run(r.query(term, relations=True))
        assert hit["entries"][0]["id"] == "MONDO:0000190"
        assert hit["relations"]["parents"]["rows"][0]["name"] == "disease"
    assert asyncio.run(r.query("I49.01"))["status"] == "not_found"
    assert asyncio.run(r.query("No such label", relations=True))["relations"] == {}


def test_single_column_isolation(books, disease, tmp_path):
    path = tmp_path / "diagnosis.csv.gz"
    with gzip.open(path, "wt") as f:
        f.write(
            'patientunitstayid,diagnosisstring,icd9code\nSENSITIVE,group|VF,"518.81, I49.01"\nSENSITIVE,group|VF,\n'
        )
    for name, field, options, n in (
        ("icd", "icd9code", dict(split=","), 2),
        ("mondo", "diagnosisstring", dict(leaf="|"), 1),
    ):
        dest = tmp_path / name
        dest.mkdir()
        report = asyncio.run(batch.run_csv(name, path, field, dest, relations=True, **options))
        assert (
            report["input_rows"] == 2 and report["model_requests"] == 0 and report["distinct_queries"] == n
        )
        text = (dest / "results.jsonl").read_text()
        assert "SENSITIVE" not in text and "group|" not in text
        if name == "mondo":
            assert "I49.01" not in text and "518.81" not in text
            assert json.loads(text)["occurrences"] == 2
        else:
            assert "MONDO:" not in text and report["multiple_rows"] == 1 and report["empty_rows"] == 1


def test_version_column_resolves_collisions(books, tmp_path):
    f = tmp_path / "test.csv"
    f.write_text("icd_code,icd_version\nE1234,9\nE1234,10\n")
    report = asyncio.run(batch.run_csv("icd", f, "icd_code", tmp_path, version_column="icd_version"))
    assert report["statuses"] == {"found": 2}
    rows = [json.loads(v) for v in (tmp_path / "results.jsonl").read_text().splitlines()]
    assert [r["entries"][0]["id"] for r in rows] == ["E123.4", "E12.34"]
    f.write_text("icd_code,icd_version\nE1234,unknown\n")
    with pytest.raises(ValueError):
        batch.column_terms(f, "icd_code", version_column="icd_version")


@pytest.mark.parametrize(
    "args",
    [
        ["loinc", "--csv", "x", "--column", "id"],
        ["mondo", "--csv", "x", "--column", "name", "--online"],
        ["check", "--online"],
        ["check", "--csv", "file"],
        ["check", "bad"],
        ["list", "--include-remote"],
        ["icd", "--on", "I49.01"],
        ["hpo", "--version", "10", "term"],
        ["icd", "--version-column", "v", "term"],
        ["icd", "--prepare", "--demo"],
        ["icd", "--prepare", "--online"],
        ["icd", "--csv", "a", "--column", "x", "--split", "xx"],
        ["icd", "--max-requests", "0", "--online", "--demo"],
        ["icd", "--demo", "--max-requests", "5"],
        ["mondo", "--demo", "--include-remote"],
    ],
)
def test_reject_accidental_egress_and_conflicts(args):
    with pytest.raises(SystemExit) as err:
        cli.arguments(None, args)
    assert err.value.code == 2


def test_batch_forbids_remote_code_even_outside_cli(tmp_path):
    with pytest.raises(ValueError, match="远程"):
        asyncio.run(batch.run_csv("loinc", tmp_path / "unread", "lab", tmp_path))


def test_add_a_new_source_without_changing_loader(monkeypatch):
    class Synthetic:
        source = "test://local"
        version = "v1"

        async def find(self, text):
            return [dict(name=text, id="synthetic-1", match="label")]

    monkeypatch.setattr(knowledge, "_registry", {})
    knowledge.register("example", Synthetic, demo="Demo", remote=False)
    with pytest.raises(ValueError):
        knowledge.register("example", Synthetic, demo="dupe")
    res = asyncio.run(check.check())
    assert res["status"] == "complete" and res["checks"]["example"]["tool"] == "query_example"


def test_probe_reports_partial_and_failed_separately(books, disease, monkeypatch):
    class Broken:
        def __init__(self):
            raise RuntimeError("do not echo credentials")

    monkeypatch.setattr(
        knowledge, "_registry", {k: v for k, v in knowledge.available().items() if k in ["icd", "mondo"]}
    )
    knowledge.register("broken", Broken, demo="Demo")
    res = asyncio.run(check.check())
    assert res["status"] == "partial" and res["checks"]["broken"]["status"] == "skipped"
    res = asyncio.run(check.check(True))
    assert res["status"] == "failed" and "credentials" not in json.dumps(res)
    assert res["checks"]["mondo"]["status"] == "connected"


def test_loinc_uses_existing_service_without_mimic(monkeypatch):
    from loinc_agent import connector as l

    monkeypatch.setattr(l, "credentials", lambda: ("demo", "dummy"))

    async def query(self, action, term):
        assert (action, term) == ("lookup", "2345-7")
        self.version = "test"
        return {"code": term, "display": "Glucose", "SYSTEM": "Ser/Plas"}

    monkeypatch.setattr(l.Loinc, "query", query)
    tool = as_tool(Resource("loinc"), "2345-7", relations=True)
    result = asyncio.run(tool())
    assert json.loads(result.content[0].text)["relations"]["SYSTEM"] == "Ser/Plas"


def test_icd_source_integrity(tmp_path, monkeypatch):
    from icd_agent import sources

    monkeypatch.setattr(sources, "ROOT", tmp_path)
    with pytest.raises(ValueError, match="prepare"):
        sources.load("9")
    (tmp_path / "diagnoses_9.json").write_text("{}")
    with pytest.raises(ValueError, match="校验"):
        sources.load("9")


@pytest.mark.parametrize("provider", ["icd", "mondo"])
def test_native_agent(mac_sandbox, books, disease, monkeypatch, provider):
    from lib.terminology.testing import setup_provider
    from .agent import ask

    r = Resource(provider)
    code = "I49.01" if provider == "icd" else "MONDO:0000190"
    steps = [("Skill", {"skill": "coding-icd10"})] if provider == "icd" else []
    steps += [
        (
            "Write",
            dict(
                file_path="/work/check.py",
                content="from local_tables import read_csv\nprint(read_csv('entries.csv'))\nprint(read_csv('relations.csv'))",
            ),
        ),
        ("Bash", dict(command="python check.py")),
        ("GenerateStructuredOutput", dict(status="found", id=code)),
    ]
    events = setup_provider(monkeypatch, steps)
    data = asyncio.run(ask(r, r.demo, relations=True))
    assert data["status"] == "complete" and data["model_requests"] == len(events)
    assert data["audit"]["scripts"][0]["table_reads"] == ["entries.csv", "relations.csv"]
    assert "diagnoses.csv" not in str(events)
    if provider == "mondo":
        assert "coding-icd10" not in str(events)
    else:
        assert data["audit"]["skill_read"]


def test_reject_unexecuted_lookup(books, monkeypatch):
    from lib.terminology.testing import setup_provider
    from .agent import ask

    setup_provider(monkeypatch, [("GenerateStructuredOutput", dict(status="found", id="I49.01"))])
    data = asyncio.run(ask(Resource("icd"), "I49.01"))
    assert data["status"] == "failed" and data["audit"]["error"] == "missing_tool_evidence"


@pytest.mark.parametrize(
    "name,term",
    [("icd", "I49.01"), ("mondo", "ventricular fibrillation"), ("loinc", "2345-7"), ("hpo", "HP:0001943")],
)
def test_options_may_precede_query(name, term):
    left = cli.arguments(None, [name, "--relations", term])
    right = cli.arguments(None, [name, term, "--relations"])
    assert left.term == right.term == term and left.relations and right.relations
    if name == "icd":
        assert cli.arguments(None, [name, "--version", "10", term]).version == "10"


def test_refuses_false_positive_from_unknown_matching_method(monkeypatch):
    class Fuzzy:
        source = "test://query"
        version = "1"

        async def find(self, value):
            return [{"id": "fuzzy", "name": "example", "match": "partial"}]

    monkeypatch.setattr(knowledge, "_registry", {})
    knowledge.register("fuzzy", Fuzzy, demo="example", remote=False)
    assert asyncio.run(Resource("fuzzy").query("example"))["status"] == "candidates"
    assert asyncio.run(check.check())["status"] == "failed"
