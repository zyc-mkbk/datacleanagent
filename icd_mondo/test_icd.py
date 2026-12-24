"""Public or synthetic codes and simulated tools only. No K29 files, credentials or network."""

import asyncio
import hashlib
import json

import pytest

from lib.terminology.runtime import digest, minimax
from lib.terminology.testing import setup_provider
from . import agent, align, catalog, knowledge, mondo
from .catalog import DEMO, Item
from mondo_agent import ontology

RIGHT = "MONDO:0000190"
DISEASE = mondo.DISEASE
ALT = "MONDO:0000111"


def uri(code):
    return ontology.BASE + code.replace(":", "_")


def term(code, title, *, refs=(), maps=(), alias=None, obsolete=False):
    meta = {
        "xrefs": [{"val": ref} for ref in refs],
        "deprecated": obsolete,
        "basicPropertyValues": [
            {"pred": mondo.SKOS + predicate, "val": f"http://purl.bioontology.org/ontology/{ns}/{icd}"}
            for predicate, ns, icd in maps
        ],
    }
    if alias:
        meta["synonyms"] = [
            {"pred": "hasExactSynonym", "val": alias},
            {"pred": "hasBroadSynonym", "val": "Too general"},
        ]
    return {"id": uri(code), "type": "CLASS", "lbl": title, "meta": meta}


def graph(*nodes):
    return {
        "id": ontology.GRAPH,
        "meta": {"version": ontology.RELEASE},
        "nodes": [term(DISEASE, "disease", refs=["ICD9:799.9"]), *nodes],
        "edges": [{"sub": n["id"], "pred": "is_a", "obj": uri(DISEASE)} for n in nodes],
    }


def right():
    return term(
        RIGHT,
        "ventricular fibrillation",
        refs=["ICD10CM:I49.01", "ICD9:427.41"],
        maps=[("exactMatch", "ICD10CM", "I49.01")],
        alias="Test synonym",
    )


@pytest.fixture
def db():
    return mondo.Mondo(graph(right(), term(ALT, "Other disease", obsolete=True)))


@pytest.mark.parametrize(
    "kind,version,value,expected",
    [
        ("diagnoses", "9", "001.0", "0010"),
        ("diagnoses", "9", "E880.1", "E8801"),
        ("diagnoses", "9", "V12.34", "V1234"),
        ("diagnoses", "10", " i49.01 ", "I4901"),
        ("diagnoses", "10", "S52.501A", "S52501A"),
        ("procedures", "9", "00.01", "0001"),
        ("procedures", "10", "0FT44ZZ", "0FT44ZZ"),
        ("procedures", "10", "I49.01", ""),
        ("diagnoses", "10", "I490.1", ""),
        ("diagnoses", "9", "12.30", ""),
        ("diagnoses", "9", "123.0.0", ""),
        ("procedures", "9", "1.00", ""),
        ("diagnoses", "10", "=A12", ""),
        ("diagnoses", "11", "E11", ""),
        ("diagnoses", "10", "E11/notes", ""),
        ("diagnoses", "10", "I49.01\nX", ""),
    ],
)
def test_code_key(kind, version, value, expected):
    assert catalog.code_key(kind, version, value) == expected


def test_predicate_and_legacy_are_distinct(db):
    candidates = db.candidates(DEMO)
    assert mondo.classify(DEMO, candidates) == ("suggested", RIGHT)
    assert set(candidates[0]["evidence"]) == {"label", "xref:ICD10CM:I49.01", "exactMatch:ICD10CM:I49.01"}
    legacy = Item("D1", "diagnoses", "9", "42741", "Old label")
    assert db.candidates(legacy)[0]["evidence"] == ["xref:ICD9:427.41"]
    assert mondo.classify(legacy, db.candidates(legacy)) == ("review", "")
    assert db.candidates(Item("D2", "diagnoses", "9", "7999", "Unspecified")) == []
    assert db.candidates(Item("D3", "diagnoses", "10", "F199", "Too general")) == []
    assert db.candidates(Item("D4", "diagnoses", "10", "F199", "Test synonym"))[0]["evidence"] == [
        "exact_synonym"
    ]
    assert db.candidates(Item("D5", "diagnoses", "10", "F199", "Test synonym with feature"))[0][
        "evidence"
    ] == ["partial_label"]
    assert not db.candidates(Item("D6", "diagnoses", "10", "F199", "Other disease"))
    assert mondo.classify(DEMO, []) == ("unmatched", "")


@pytest.mark.parametrize("predicate", ["broadMatch", "narrowMatch", "relatedMatch", "closeMatch"])
def test_nonexact_mappings_are_reviewed(predicate):
    db = mondo.Mondo(graph(term(RIGHT, "similar diagnosis", maps=[(predicate, "ICD10CM", "I49.01")])))
    assert mondo.classify(DEMO, db.candidates(DEMO)) == ("review", "")


def test_no_mixed_namespaces_ranges_or_invalid_diseases():
    g = graph(
        term(RIGHT, "only WHO", refs=["ICD10WHO:I49.01", "ICD10CM:I49-I50"]),
        term(ALT, "obsolete", maps=[("exactMatch", "ICD10CM", "I49.01")], obsolete=True),
    )
    g["nodes"].append(term("MONDO:9999999", DEMO.title, refs=["ICD10CM:I49.01"]))
    db = mondo.Mondo(g)
    assert db.candidates(DEMO) == []


def test_ambiguity_cannot_imply_equivalence():
    db = mondo.Mondo(graph(right(), term(ALT, "other", maps=[("exactMatch", "ICD10CM", "I49.01")])))
    assert len(db.candidates(DEMO)) == 2
    assert mondo.classify(DEMO, db.candidates(DEMO)) == ("review", "")
    db = mondo.Mondo(
        graph(
            term(
                RIGHT,
                "mixed",
                maps=[("exactMatch", "ICD10CM", "I49.01"), ("broadMatch", "ICD10CM", "I49.01")],
            )
        )
    )
    assert mondo.classify(DEMO, db.candidates(DEMO)) == ("review", "")


def test_procedures_and_unknown_entries_never_invoke_model(db):
    for typ, code, title, status in [
        ("procedures", "0FT44ZZ", DEMO.title, "icd_only"),
        ("diagnoses", "I4901", "", "icd_unknown"),
    ]:
        row = Item("P01", typ, "10", code, title)
        result = asyncio.run(align.align(row, db, object()))
        assert result["status"] == status and not result["mondo_id"] and not result["candidates"]


def test_scoped_model_inputs(db):
    row = Item("LOCAL", "diagnoses", "10", "I4901", DEMO.title, 123456)
    ws = align.ICDWorkspace(row, db, db.candidates(row))
    assert set(ws.inputs) == {"/work/item.json"}
    assert set(json.loads(ws.inputs["/work/item.json"])) == {"system", "code", "title"}

    def ask(name):
        return asyncio.run(ws.local_query({"view": name}))

    for name in (RIGHT, "../file", "diagnoses.csv", "procedures.csv", "search:unrelated", 1):
        assert ask(name)[0] == 403
    assert asyncio.run(ws.local_query({"view": "icd.csv", "subject_id": "1"}))[0] == 403
    assert asyncio.run(ws.request("https://example.com", {}))[0] == 403
    assert ask("icd.csv")[1] == [row.visible()]
    assert ask("mondo.csv")[1][0]["id"] == RIGHT
    assert ask(RIGHT)[1][0]["name"] == db.terms[RIGHT]["name"]
    assert ask("search:ventricular fibrillation")[0] == 200
    assert ask(ALT)[0] == 403


def test_ontology_provenance(tmp_path, monkeypatch):
    p = tmp_path / "m.json"
    p.write_text(json.dumps({"graphs": [graph(right())]}))
    with pytest.raises(ValueError):
        mondo.read_snapshot(p)
    monkeypatch.setattr(ontology, "SHA256", digest(p))
    assert mondo.read_snapshot(p)["id"] == ontology.GRAPH
    monkeypatch.setattr(ontology, "RELEASE", "changed")
    with pytest.raises(ValueError):
        mondo.read_snapshot(p)


def test_source_integrity_and_counting(tmp_path, monkeypatch):
    for k in catalog.DICTIONARIES:
        p = tmp_path / (k + ".csv")
        p.write_text("subject_id,icd_version,icd_code\nsecret,9,0010\nsecret,9,0010\n")
    pins = tmp_path / "pins.json"
    pins.write_text(json.dumps({f.name: digest(f) for f in tmp_path.glob("*.csv")}))
    monkeypatch.setattr(catalog, "PINS", pins)
    monkeypatch.setattr(catalog, "LABS", tmp_path / "labs.csv")
    monkeypatch.setattr(catalog, "titles", lambda k: {("9", "0010"): k})
    rows = catalog.k29()
    assert [(r.kind, r.count, r.code, r.title) for r in rows] == [
        ("diagnoses", 2, "0010", "diagnoses"),
        ("procedures", 2, "0010", "procedures"),
    ]
    assert catalog.select(rows, [], pilot=True) == [rows[0]]
    assert catalog.select(rows, ["P0001"]) == [rows[1]]
    for keys in ([], ["D0001", "D0001"], ["X"]):
        with pytest.raises(ValueError):
            catalog.select(rows, keys)
    (tmp_path / "procedures.csv").write_text("changed")
    with pytest.raises(ValueError):
        catalog.k29()


def test_scoped_relation_pages(db, monkeypatch):
    monkeypatch.setattr(ontology, "PAGE_SIZE", 1)
    r = knowledge.Relations(db, RIGHT, "auto")
    assert r.query(["parents", "children"])["parents"]["rows"][0]["id"] == DISEASE
    assert r.query(["identifiers"])["identifiers"]["more"]
    assert r.query(["identifiers"], 1)["identifiers"]["page"] == 1
    with pytest.raises(ValueError):
        r.query(["children"])
    for keys, page in ((["genes"], 0), (["children"], 1), (["parents"], -1), (["parents"], True)):
        with pytest.raises(ValueError):
            knowledge.Relations(db, RIGHT, "auto").query(keys, page)


@pytest.mark.parametrize(
    "args",
    [
        ["--version", "10", "--demo"],
        ["--demo", "D01"],
        ["--all-tables", "--online"],
        ["--demo", "--pilot"],
        ["--demo", "--procedure"],
        ["--demo", "--max-requests", "1"],
        ["--demo", "--online", "--max-requests", "0"],
        ["--reuse", "folder"],
        ["--demo", "--focus", "auto"],
        ["--prepare", "--online"],
        ["--prepare", "--relations"],
        ["--k29", "--demo"],
    ],
)
def test_bad_combinations(args):
    with pytest.raises(SystemExit) as exc:
        agent.cli(args)
    assert exc.value.code == 2


def test_mapping_lock_and_offline_reuse(db, monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "OUTPUT", tmp_path)
    monkeypatch.setattr(mondo, "read_snapshot", lambda: graph(right()))
    monkeypatch.setattr(agent, "minimax", lambda **kw: pytest.fail("must be local"))
    dest = agent.cli(["--demo", "--relations"])
    assert agent.load_verified(dest, db, [], False, False) == ("public_demo", {"DEMO": RIGHT})
    kb = json.loads((dest / "knowledge.json").read_text())
    assert kb["terms"][RIGHT]["source"] == "host"
    before = (dest / "mapping.csv").read_bytes()
    other = agent.cli(["--reuse", str(dest), "--relations", "--focus", "hierarchy", "DEMO"])
    assert set(json.loads((other / "knowledge.json").read_text())["terms"][RIGHT]["pages"]) == {
        "parents",
        "children",
    }
    assert (dest / "mapping.csv").read_bytes() == before
    for path in ("mapping.csv", "evidence.jsonl"):
        f = dest / path
        orig = f.read_bytes()
        f.write_bytes(orig + b" ")
        with pytest.raises(ValueError):
            agent.load_verified(dest, db, [], True, False)
        f.write_bytes(orig)
    with pytest.raises(ValueError):
        agent.load_verified(dest, db, ["not-there"], False, False)


def workflow():
    code = """from local_tables import read_csv
print(read_csv('icd.csv'))
hits=read_csv('mondo.csv')
print(read_csv(hits[0]['id']))
"""
    return [
        ("Skill", {"skill": "coding-icd10"}),
        ("Write", dict(file_path="/work/check.py", content=code)),
        ("Bash", dict(command="python check.py")),
        ("GenerateStructuredOutput", dict(status="propose", mondo_id=RIGHT, reason="verified")),
        ("query_mondo_relations", dict(relations=["parents", "children"])),
        (None, {}),
    ]


def test_full_native_cli(mac_sandbox, monkeypatch, tmp_path):
    monkeypatch.setattr(catalog, "OUTPUT", tmp_path)
    monkeypatch.setattr(mondo, "read_snapshot", lambda: graph(right()))
    events = setup_provider(monkeypatch, workflow(), retry=True)
    dest = agent.cli(["--demo", "--online", "--relations", "--max-requests", "7"])
    r = json.loads((dest / "summary.json").read_text())
    assert r["model_requests"] == len(events) == 7 and r["status"] == "complete"
    assert [a for a, _ in events] == ["Bearer mock1"] + ["Bearer mock2"] * 6
    assert len(r["key_switches"]) == 1
    assert "I4901" in events[0][1] and "I4901" not in events[-1][1]
    info = json.loads((dest / "evidence.jsonl").read_text())
    assert info["status"] == "suggested" and info["mondo_id"] == RIGHT
    assert info["skill_read"] and info["skills_read"] == ["coding-icd10"]
    assert info["scripts"][0]["table_reads"] == ["icd.csv", "mondo.csv", RIGHT]
    assert {"Bash", "Read", "Write", "Edit", "Glob", "Grep", "Skill"} <= set(info["tools"])
    assert json.loads((dest / "knowledge.json").read_text())["terms"][RIGHT]["source"] == "agent"
    assert not any("mock1" in f.read_text() or "mock2" in f.read_text() for f in dest.iterdir())


@pytest.mark.parametrize("variant", ["skip_skill", "fake_code", "skip_script", "review", "budget"])
def test_fail_closed(mac_sandbox, db, monkeypatch, variant):
    steps = workflow()
    if variant == "skip_skill":
        steps.pop(0)
    elif variant == "fake_code":
        steps[3][1]["mondo_id"] = ALT
    elif variant == "skip_script":
        steps = steps[:1] + steps[3:]
    elif variant == "review":
        steps[3][1]["status"] = "review"
    events = setup_provider(monkeypatch, steps)

    async def test():
        model = minimax(project_only=True)
        budget = align.Budget(model, 1 if variant == "budget" else 8)
        try:
            result = await align.align(DEMO, db, budget)
            assert not result["mondo_id"]
            if variant == "budget":
                assert result["status"] == "budget_limit" and budget.used == len(events) == 1
                assert not budget.switches
                assert (await align.align(DEMO, db, budget))["status"] == "not_run"
            elif variant == "review":
                assert result["status"] == "review" and result["candidate_id"] == RIGHT
            else:
                assert result["status"] == "failed"
            assert model.client._client.event_hooks["request"] == []
        finally:
            await model.client.close()

    asyncio.run(test())


def test_upstream_skill_is_unmodified():
    for fname, expected in {
        "SKILL.md": "dc99b34f3d63a8f9d49d9a25aa1945f48ad8f66a",
        "references/icd10-chapters.md": "16fc34b9697ed2424c0733df0ffe3aebc800580c",
    }.items():
        data = (align.SKILL / fname).read_bytes()
        assert hashlib.sha1(f"blob {len(data)}\0".encode() + data).hexdigest() == expected


def test_read_one_verified_relation_offline(monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(catalog, "OUTPUT", tmp_path)
    monkeypatch.setattr(mondo, "read_snapshot", lambda: graph(right()))
    dest = agent.cli(["--demo", "--relations", "--focus", "hierarchy"])
    assert "父类 1 项 disease" in capsys.readouterr().out
    result = knowledge.evidence(dest, "DEMO")
    assert result["checksum_verified"] and result["id"] == RIGHT and result["ontology"] == mondo.URL
    assert set(result["pages"]) == {"parents", "children"}
    with pytest.raises(ValueError):
        knowledge.evidence(dest, "UNKNOWN")
    path = dest / "knowledge.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError, match="文件已更改"):
        knowledge.evidence(dest, "DEMO")


def test_wrong_id_in_relation_attempt_counts_towards_limit(db):
    session = knowledge.Relations(db, RIGHT, "hierarchy")
    for _ in range(3):
        with pytest.raises(ValueError, match="invalid_query"):
            session.query(relations=["parents"], code=ALT)
    assert not session.pages and len(session.calls) == 3
    with pytest.raises(ValueError, match="call_limit"):
        session.query(["children"])


def test_online_flag_requires_full_name():
    with pytest.raises(SystemExit) as exc:
        agent.cli(["--demo", "--on"])
    assert exc.value.code == 2
