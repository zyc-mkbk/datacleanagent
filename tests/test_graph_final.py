"""Synthetic scoring contracts shared by Val, sealed graph Test, and CPU-only Test."""
import csv
import hashlib
import io
import json
from pathlib import Path
import zipfile

import pytest

from scoring.final import score_final
from scoring.graph_val_feedback import public_graph_feedback, score_validation_cells
from scoring.score_joint_cells import _raw_digest

CHART = "icu/chartevents"
HEADER = ["subject_id", "itemid", "charttime", "value", "valuenum"]
JOINT = ["table", "raw_row_index", "column", "prediction", "decision_source",
         "graph_prediction", "repair_applied", "repaired_value"]
NATIVE = ["raw_file", "raw_row_index", "column", "split", "raw_dirty_value", "repaired_value", "itemid"]


def write(path, header, rows=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        out = csv.writer(f)
        out.writerow(header)
        out.writerows(rows)


def make(tmp, split="validation"):
    d, c = tmp / "dirty" / split, tmp / "baseline" / ("val" if split == "validation" else split)
    first = ["a", "221111", "t", "x", "3"]
    overlay = ["a", "99222222", "t2", "bad", "700"]
    injected = ["a", "999001", "t", "1", "1"]
    raw = [first, first, injected, overlay]
    original = [first, ["a", "222222", "t2", "ok", "20"]]
    for root, values in [(d, raw), (c, original)]:
        write(root / "keys.csv", ["hadm_id"], [["s"]])
        write(root / "raw" / (CHART + ".csv"), HEADER, values)
        write(root / "raw/icu/inputevents.csv", ["amount", "other"], [["3" if root == c else "3.00", "3"]])
        write(root / "raw/icu/outputevents.csv", ["value"], [["100" if root == c else "100.0"]])
    write(d / "reference" / (CHART + ".csv"), ["itemid", "valuenum"])
    write(d / "reference/icu/inputevents.csv", ["amount", "other"])
    write(d / "reference/icu/outputevents.csv", ["value"])
    write(d / "mimic_native_error_log.csv", NATIVE, [[CHART + ".csv", 1, "valuenum", split, "700.0", "12", "222222"]])
    rows = []
    for i, values in enumerate(raw, 1):
        for field, value in zip(HEADER, values):
            if field == "charttime":
                decision = ["", "agent_unreviewed", 1, 0, ""]
            elif field == "valuenum":
                decision = [1, "agent_error", 0, 1, "12.0" if i == 4 else "3.00" if i == 1 else "0"]
            elif field == "value":
                decision = [1, "agent_error", 0, 1, "discarded"]
            else:
                decision = [1, "graph_uncertain", 1, 0, ""]
            rows.append([CHART, i, field, *decision])
    rows.extend([["icu/inputevents", 1, "amount", 1, "agent_error", 0, 1, "3.0"],
                 ["icu/inputevents", 1, "other", 1, "agent_error", 0, 1, "3.0"],
                 ["icu/outputevents", 1, "value", 1, "agent_error", 1, 1, "99"]])
    evidence = tmp / split / "combined_predictions.csv"
    write(evidence, JOINT, rows)
    return d, c, evidence, rows


def test_final_scope_native_override_explicit_alarm_and_exact_numbers(tmp_path, monkeypatch):
    d, c, evidence, rows = make(tmp_path)
    dt, ct, et, _ = make(tmp_path, "test")
    original = Path.open

    def guard(path, *args, **kwargs):
        assert not path.name.startswith("modification_log"), "final must not read legacy logs"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "open", guard)
    cells = score_validation_cells(d / "raw", c, evidence, reference=d / "reference")
    assert cells["status"] == "PASS" and cells["caliber"] == "final"
    a = cells["alignment"]
    assert (a["added_rows"], a["duplicate_rows"], a["inserted_rows"], a["native_ledger_cells"]) == (2, 1, 1, 1)
    g = cells["groups"]["all"]
    assert (g["scored_original_cells"], g["effective_error_cells"]) == (7, 3)
    # Script alarm on a clean numeric equivalent is still a false detection.
    # The missed alias has a graph flag only. A wrong edit costs both FP and FN.
    assert [g["detection"][k] for k in ("tp", "fp", "fn")] == [2, 3, 1]
    assert [g["repair"][k] for k in ("tp", "fp", "fn", "attempted")] == [1, 2, 2, 3]
    fb = public_graph_feedback({"metrics": {}, "file_reports": []}, cells,
                               round_index=1, best_score=0, promoted=False)
    assert fb["error_metrics_scope"] == "final"
    assert fb["error_detection"] == dict(precision=.4, recall=.667, f1=.5)
    assert fb["error_repair"] == dict(precision=.333, recall=.333, f1=.333)
    assert not any(k in json.dumps(fb) for k in ["raw_dirty_value", "alignment", "ledger", "native", "sha256"])
    archive = tmp_path / "graph_detection.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.write(et, "combined_predictions.csv")
        z.writestr("summary.json", json.dumps(dict(evidence_schema_version=2, model_sha256="synthetic",
                   raw_sha256=_raw_digest(dt / "raw", historical=False), cell_count=len(rows),
                   changed_count=sum(row[6] for row in rows))))
    assert score_final(dt, ct, evidence=archive)["groups"] == cells["groups"]


def test_script_archive_same_decisions_as_dense_csv(tmp_path):
    d, c, evidence, rows = make(tmp_path, "test")
    package = tmp_path / "package"
    write(package / "record.csv", ["col"], [["one"]])
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["table", "raw_row_index", "column", "decision", "original_value", "repaired_value", "repair_confirmed"])
    for table, i, col, _, source, _, applied, new in reversed(rows):
        if source == "agent_error":
            with (d / "raw" / (table + ".csv")).open() as f:
                old = list(csv.DictReader(f))[i-1][col]
            writer.writerow([table, i, col, "error", old, new, applied])
    raw = stream.getvalue().encode()
    archive = package / "script_reviews.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("reviews.csv", raw)
        z.writestr("execution.json", json.dumps(dict(mode="cpu_script_no_graph",
            result={"record.csv": hashlib.sha256((package / "record.csv").read_bytes()).hexdigest()},
            reviews_sha256=hashlib.sha256(raw).hexdigest())))
    assert score_final(d, c, evidence=archive)["groups"] == score_final(d, c, evidence=evidence)["groups"]
    write(package / "record.csv", ["altered"])
    with pytest.raises(ValueError, match="hashes"):
        score_final(d, c, evidence=archive)


@pytest.mark.parametrize("defect", ["missing", "duplicate", "coordinate", "evidence", "wrong_value", "reference"])
def test_final_corruption_never_falls_back(tmp_path, defect):
    d, c, evidence, rows = make(tmp_path)
    ledger = d / "mimic_native_error_log.csv"
    if defect == "missing":
        ledger.unlink()
    elif defect == "evidence":
        write(evidence, JOINT, rows[1:])
    elif defect == "reference":
        (d / "reference/icu/inputevents.csv").unlink()
    else:
        row = [CHART + ".csv", 9 if defect == "coordinate" else 1, "valuenum", "validation",
               "701" if defect == "wrong_value" else "700", "12", "222222"]
        write(ledger, NATIVE, [row] * (2 if defect == "duplicate" else 1))
    cells = score_validation_cells(d / "raw", c, evidence, reference=d / "reference")
    assert cells["status"] == "UNAVAILABLE" and cells["caliber"] == "final"


def test_indistinguishable_copies_require_equivalent_reviews(tmp_path):
    d, c, evidence, _ = make(tmp_path)
    row = ["a", "221111", "merged", "x", "3"]
    write(d / "raw/icu/chartevents.csv", HEADER, [row] * 3)
    write(c / "raw/icu/chartevents.csv", HEADER, [row[:2]+[t]+row[3:] for t in ("t1", "t2")])
    write(d / "mimic_native_error_log.csv", NATIVE)
    rows = [[CHART, i, col, 0, "agent_clean", 0, 0, ""] for i in (1, 2, 3) for col in HEADER]
    rows.extend([["icu/inputevents", 1, col, 0, "agent_clean", 0, 0, ""] for col in ("amount", "other")])
    rows.append(["icu/outputevents", 1, "value", 0, "agent_clean", 0, 0, ""])
    write(evidence, JOINT, rows)
    assert score_final(d, c, evidence=evidence)["alignment"]["indistinguishable_anchors"] == 1
    rows[9][3:5] = [1, "agent_error"]
    write(evidence, JOINT, rows)
    with pytest.raises(ValueError, match="Ambiguous chart reviews"):
        score_final(d, c, evidence=evidence)
