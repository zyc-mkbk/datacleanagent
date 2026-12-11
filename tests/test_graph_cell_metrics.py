import csv
import json
import zipfile
from pathlib import Path

import pytest

from scoring.score_joint_cells import _raw_digest, score_split


def write(path, header, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


@pytest.fixture
def sample(tmp_path):
    dirty, clean = tmp_path/"dirty/validation", tmp_path/"clean/val"
    name = "icu/chartevents.csv"
    header = ["charttime", "v"]
    clean_rows = [("a", "A"), ("b", "B"), ("c", ""), ("d", "D")]
    dirty_rows = [("bad1", "bad2"), ("inserted", "injected"), ("b", "B"),
                  ("bad3", "bad4"), ("d", "bad5")]
    write(dirty/"raw"/name, header, dirty_rows)
    write(clean/"raw"/name, header, clean_rows)
    for d in (dirty, clean):
        write(d/"keys.csv", ["hadm_id"], [["01"]])
    log_header = ["operation", "raw_file", "raw_row_index", "column", "clean_value", "dirty_value"]
    write(dirty/"modification_log.csv", log_header, [
        ("cell_update", name, 0, "charttime", "a", "bad1"),
        ("cell_update", name, 0, "v", "A", "bad2"),
        ("insert", name, 0, "", "", ""),
        ("cell_update", name, 1, "v", "B", "B"),
        ("cell_update", name, 2, "charttime", "c", "temp"),
        ("cell_update", name, 2, "charttime", "temp", "bad3"),
        ("cell_update", name, 2, "v", "", "bad4"),
        ("cell_update", name, 3, "v", "D", "bad5"),
    ])
    fields = ["table", "raw_row_index", "column", "prediction", "decision_source",
              "graph_prediction", "repair_applied", "repaired_value"]
    decisions = [
        ("", "agent_uncertain", 1, 0, ""), (1, "agent_error", 1, 1, "wrong,\nvalue"),
        ("", "agent_unreviewed", 0, 0, ""), (1, "agent_error", 1, 1, "ignored"),
        (0, "agent_clean", 1, 0, ""), (1, "agent_error", 0, 1, "misrepair"),
        (1, "agent_error", 0, 1, "c"), (1, "agent_error", 1, 1, ""),
        ("", "agent_uncertain", 1, 0, ""), (0, "agent_clean", 1, 0, ""),
    ]
    evidence = tmp_path/"combined_predictions.csv"
    write(evidence, fields, [("icu/chartevents", i//2+1, header[i%2], *d) for i,d in enumerate(decisions)])
    return dirty, clean, evidence


def test_score_counts(sample):
    dirty, clean, evidence = sample
    r = score_split(dirty, clean, evidence=evidence)
    assert r["evidence_mode"] == "reviewed"
    assert r["split"] == "validation"
    assert r["alignment"] == dict(added_rows=1, added_row_cells=2, all_changed_cells=5,
                                  net_unchanged_logged_cells=1, overwritten_update_records=1, tables=1)
    g = r["groups"]["all"]
    assert (g["scored_original_cells"], g["effective_injected_error_cells"]) == (8, 5)
    assert (g["graph"]["tp"], g["graph"]["fp"], g["graph"]["fn"]) == (4, 2, 1)
    combined = g["combined"]
    assert (combined["tp"], combined["fp"], combined["fn"]) == (3, 1, 2)
    assert combined["coverage"] == 6/8
    assert combined["abstained_on_clean"] == combined["abstained_on_error"] == 1
    assert combined["recall"] == 3/5
    repair = g["repair"]
    assert (repair["tp"], repair["fp"], repair["fn"]) == (2, 2, 3)
    assert repair["wrong_new_value_on_error"] == repair["changed_previously_clean"] == 1
    assert g["reviews"] == {"alarms_rejected": 2, "rejected_true_negatives": 1, "rejected_actual_errors": 1,
                            "misses_added": 2, "added_actual_errors": 1, "added_false_alarms": 1}
    assert r["groups"]["icu_chartevents_charttime"]["combined"]["coverage"] == 0.5
    assert r["groups"]["other"]["combined"]["coverage"] == 1.0


def test_frozen_archive_requires_matching_raw_and_counts(sample, tmp_path):
    dirty, clean, csv_path = sample
    archive = tmp_path/"graph_detection.zip"
    summary = dict(evidence_schema_version=2, cell_count=10, changed_count=5,
                   model_sha256="a"*64, raw_sha256=_raw_digest(dirty/"raw", historical=False))
    def save():
        with zipfile.ZipFile(archive, "w") as z:
            z.write(csv_path, "combined_predictions.csv")
            z.writestr("summary.json", json.dumps(summary))
    save()
    report = score_split(dirty, clean, evidence=archive)
    assert report["model_sha256"] == "a"*64
    assert report["groups"] == score_split(dirty, clean, evidence=csv_path)["groups"]
    summary["changed_count"] = 0
    save()
    with pytest.raises(ValueError, match="repair count"):
        score_split(dirty, clean, evidence=archive)
    (dirty/"raw"/"salt").write_text("altered raw tree")
    with pytest.raises(ValueError, match="identity"):
        score_split(dirty, clean, evidence=archive)


@pytest.mark.parametrize(("target", "find", "replacement", "error"), [
    ("csv", "icu/chartevents,1,charttime", "icu/chartevents,2,charttime", "coordinate"),
    ("csv", ",agent_uncertain,1,0,", ",graph_uncertain,1,0,", "fallback"),
    ("csv", ",agent_clean,1,0,", ",agent_clean,1,1,", "Repair"),
    ("csv", ",agent_clean,1,0,", ",agent_clean,1,0,extra", "repair value"),
    ("dirty", "b,B", "b,unlogged", "Logged cell"),
    ("dirty", "d,bad5", "unlogged,bad5", "Unlogged difference"),
    ("log", "insert,icu", "delete,icu", "Unsupported"),
])
def test_invalid_inputs_fail_closed(sample, target, find, replacement, error):
    dirty, clean, evidence = sample
    path = {"csv": evidence, "dirty": dirty/"raw/icu/chartevents.csv", "log": dirty/"modification_log.csv"}[target]
    content = path.read_text()
    assert find in content
    path.write_text(content.replace(find, replacement, 1))
    with pytest.raises(ValueError, match=error):
        score_split(dirty, clean, evidence=evidence)
