"""All clinical-style statements here are synthetic. No external service or real notes required."""

import csv
import json
import sys

import pytest

from . import agent, notes


PANEL = {
    "H01": {"name": "Fever", "code": "HP:0001945"},
    "H02": {"name": "Hyperglycemia", "code": "HP:0003074"},
    "H03": {"name": "Hypoglycemia", "code": "HP:0001943"},
    "H14": {"name": "Nausea", "code": "HP:0002018"},
    "H15": {"name": "Vomiting", "code": "HP:0002013"},
    "H20": {"name": "Cough", "code": "HP:0012735"},
    "H25": {"name": "Hematemesis", "code": "HP:0002248"},
}
TOKENS = notes.matcher(PANEL)


def results(text):
    return [(k, status) for k, _, _, _, status, _ in notes.mentions(text, TOKENS)]


@pytest.mark.parametrize("statement,expected", [
    ("She had fever.", "candidate"),
    ("The patient was admitted with FEVER.", "candidate"),
    ("She reported fever to 101.", "candidate"),
    ("She has a two-day history of fever.", "candidate"),
    ("Fever resolved after treatment.", "candidate"),
    ("She had possible fever.", "uncertain"),
    ("May develop fever.", "uncertain"),
    ("Cannot rule out fever.", "uncertain"),
    ("Cannot exclude fever.", "uncertain"),
    ("No fever.", "negated"),
    ("She did not develop fever.", "negated"),
    ("She didn't develop fever.", "negated"),
    ("Fever cannot be excluded.", "uncertain"),
    ("She never developed fever.", "negated"),
    ("She has not had fever.", "negated"),
    ("Fever was denied.", "negated"),
    ("Fever: no.", "negated"),
    ("She remained fever-free.", "negated"),
    ("She has no change in fever.", "review"),
    ("Father developed fever.", "family_history"),
    ("The patient reports a remote history of fever.", "history"),
    ("If she develops fever seek help.", "instruction"),
    ("Call the clinic for fever.", "instruction"),
    ("Acetaminophen for fever as needed.", "instruction"),
    ("Consider fever.", "uncertain"),
    ("Monitor for fever.", "instruction"),
    ("She has a risk of fever.", "instruction"),
    ("She reports no further fever.", "negated"),
    ("Her mother has fever.", "family_history"),
    ("She has fever?", "uncertain"),
    ("She had fevers.", "candidate"),
    ("Denies having fever.", "negated"),
    ("She presented with fever.", "candidate"),
])
def test_scope(statement, expected):
    assert results("Hospital Course: " + statement) == [("H01", expected)]


def test_sections_and_aliases():
    assert results("""Family History: high blood sugar
Past Medical History: hypoglycemia
History of Present Illness: presented with vomiting blood.
Discharge diagnosis: Hyperglycemia
Discharge Medications: PRN for nausea.
Discharge Instructions: If you have a fever call your doctor.""") == [
        ("H02", "family_history"), ("H03", "history"), ("H25", "candidate"),
        ("H02","candidate"), ("H14","medication"), ("H01","instruction")]
    assert not results("Chief Complaint: glucose 300 mg/dL. Afebrile.")
    assert results("No heading: Fever") == [("H01","review")]


def test_scope_stops_and_conflicts():
    assert results("HPI: Denies fever, nausea or\nvomiting but reports cough.") == [
        ("H01", "negated"), ("H14", "negated"), ("H15", "negated"), ("H20","candidate")]
    assert results("HPI: History of cough, now with fever.") == [("H20","history"),("H01","candidate")]
    assert results("HPI: No fever. She developed cough.") == [("H01","negated"),("H20","candidate")]
    assert notes.reduce_status(["negated","candidate"]) == "conflict"
    assert notes.reduce_status(["candidate","uncertain"]) == "conflict"
    assert notes.reduce_status(["instruction","candidate"]) == "candidate"


def test_deduplicate_and_no_source_content(tmp_path):
    path, out = tmp_path/"notes.csv", tmp_path/"local_index.csv"
    sentences = ["HPI: She developed fever. She reported fevers.\nDischarge instructions: Call for fever.",
                 "Hospital course: No fever. She had fever.",
                 "Discharge instructions: Return for high blood sugar.", ""]
    with path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["note_id","subject_id","text"])
        for text in sentences:
            writer.writerow(["sensitive-note","sensitive-patient",text])
    before = notes.digest(path)
    with out.open("w", newline="") as f:
        size, contexts, terms = notes.scan(path,PANEL,csv.writer(f))
    assert notes.digest(path) == before
    assert size["notes"] == 4 and size["empty"] == 1 and size["notes_with_candidate"] == 1
    assert size["mentions"] == sum(contexts.values()) == 6
    assert terms["H01"]["literal_notes"] == 2 and terms["H02"]["literal_notes"] == 0
    assert terms["H01"]["candidate"] == 1 and terms["H01"]["conflict"] == 1
    assert terms["H02"]["instruction"] == 1 and "sensitive" not in out.read_text()
    with out.open(newline="") as f:
        for row,key,a,b,section,mstatus,status,code in csv.reader(f):
            assert sentences[int(row)-1][int(a):int(b)].lower() in ("fever", "fevers", "high blood sugar")
            assert bool(code) == (status == mstatus == "candidate")


@pytest.mark.parametrize("args", [["--online"], ["--lookup"], ["--csv","notes.csv"], ["Fever"]])
def test_note_mode_is_always_offline(monkeypatch, args):
    monkeypatch.setattr(agent, "minimax", lambda: pytest.fail("unexpected model"))
    monkeypatch.setattr(sys,"argv",["dataclean hpo","--k29-notes"] + args)
    with pytest.raises(SystemExit) as ex:
        agent.cli()
    assert ex.value.code == 2


def test_catalog_tamper_is_detected(tmp_path):
    (tmp_path/"summary.json").write_text(json.dumps(dict(mapping_sha256="wrong")))
    (tmp_path/"mapping.csv").write_text("item,phenotype")
    with pytest.raises(ValueError,match="校验"):
        notes.catalog(tmp_path)
