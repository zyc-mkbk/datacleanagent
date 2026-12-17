"""Versioned, Agent-authored decisions on generated raw views only."""

import csv
import json
import shutil
from pathlib import Path

import pytest

from workflow.graph_evidence import EvidenceLedger
from workflow.graph_pseudo import _TRACE_COLUMNS, _REVIEW_COLUMNS, select_reviewed_cells


def write(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        csv.writer(f).writerows(rows)


def read(path):
    with Path(path).open(newline="") as f:
        return list(csv.reader(f))


A = ("events", 1, "hadm_id")
B = ("events", 1, "stay_id")
C = ("visits", 1, "hadm_id")
D = ("visits", 1, "stay_id")
E = ("visits", 1, "time")
F = ("visits", 2, "time")
G = ("visits", 2, "stay_id")


@pytest.fixture
def data(tmp_path):
    raw = tmp_path / "raw"
    write(raw / "events.csv", [["hadm_id", "stay_id"], ["broken", "77"]])
    write(raw / "visits.csv", [["hadm_id", "stay_id", "time"], ["12", "88", "5"], ["45", "11", "8"]])
    return EvidenceLedger(raw, tmp_path / "ledger")


def run(data, i, rows, alarms=(), legacy=False):
    p = data.raw.parent / str(i)
    repaired = p / "repaired"
    shutil.copytree(data.raw, repaired)
    raw = {t.stem: read(t) for t in data.raw.glob("*.csv")}
    review = [list(_REVIEW_COLUMNS if legacy else _TRACE_COLUMNS)]
    predictions = [["table", "raw_row_index", "column", "dirty_score", "threshold", "prediction"]]
    for table, vals in sorted(raw.items()):
        for index, record in enumerate(vals[1:], 1):
            for col in vals[0]:
                loc = (table, index, col)
                flag = int(loc in alarms)
                predictions.append([*loc, flag, 0.5, flag])
    for loc, decision, basis, refs, new, fix_refs in rows:
        table, n, col = loc
        grid = raw[table]
        j = grid[0].index(col)
        old = grid[n][j]
        grid[n][j] = old if new is None else new
        row = [*loc, decision, old, grid[n][j], int(old != grid[n][j])]
        if not legacy:
            row.extend(
                [
                    2,
                    "check_1",
                    "alarm" if loc in alarms else "rule",
                    basis,
                    "independent lookup" if basis else "",
                    json.dumps(refs),
                    json.dumps(fix_refs),
                ]
            )
        review.append(row)
    for name, vals in raw.items():
        write(repaired / (name + ".csv"), vals)
    preds, reviews = p / "pred.csv", p / "reviews.csv"
    write(preds, predictions)
    write(reviews, review)
    select_reviewed_cells(
        raw_dir=data.raw,
        repaired_dir=repaired,
        predictions_before=preds,
        reviews_path=reviews,
        output_dir=p / "inference",
        train_passed=True,
    )
    return data.update(i, reviews, repaired, p / "out", predictions=preds)


def test_four_directions_two_columns_and_digest(data):
    rows = [
        (A, "error", "mismatch", [C], "12", [C]),
        (B, "error", "mismatch", [D], "88", [D]),
        (E, "clean", "match", [C], None, []),
        (F, "clean", "match", [G], None, []),
    ]
    report = run(data, 1, rows, [A, E])
    assert report["counts"] == {"raw_error": 2, "raw_clean": 2, "repaired_clean": 2}
    assert read(Path(report["repaired_root"]) / "events.csv")[1] == ["12", "88"]
    assert report["audit"]["active_cells"] == 4
    assert run(data, 2, rows, [A, E])["digest"] == report["digest"]
    assert run(data, 3, [], [])["digest"] == report["digest"]
    stats = json.loads((data.raw.parent / "1/inference/report.json").read_text())
    assert all(
        stats["review_outcomes"][n] == 1
        for n in (
            "graph_alarm_rejected",
            "graph_miss_found",
            "graph_error_confirmed",
            "graph_clean_confirmed",
        )
    )


def test_alarm_on_support_independently_verified_or_withheld(data):
    pair = (A, "error", "mismatch", [C], "12", [C])
    assert not run(data, 1, [pair], [A, C])["label_ids"]
    assert not run(data, 2, [pair, (C, "clean", "match", [A], None, [])], [C])["label_ids"]
    result = run(data, 3, [pair, (C, "clean", "match", [D, E], None, [])], [A, C])
    assert result["counts"] == {"raw_error": 1, "repaired_clean": 1, "raw_clean": 1}
    result = run(data, 4, [(E, "error", "violation", [], None, [])])
    assert len(result["revoked_ids"]) == 3
    assert result["counts"]["raw_error"] == 1


def test_intrinsic_error_survives_unsupported_replacement(data):
    r = run(data, 1, [(A, "error", "violation", [], "12", [C])], [A, C])
    assert r["counts"] == {"raw_error": 1, "raw_clean": 0, "repaired_clean": 0}
    assert not r["views"]["repaired"]


def test_precise_revocation_and_recovery(data):
    a = (A, "error", "mismatch", [C], "12", [C])
    b = (B, "error", "mismatch", [D], "88", [D])
    original = run(data, 1, [a, b])
    bad = run(data, 2, [(C, "error", "violation", [], None, [])])
    assert len(bad["revoked_ids"]) == 2
    assert read(Path(bad["repaired_root"]) / "events.csv")[1] == ["broken", "88"]
    assert run(data, 3, [a, b])["digest"] == bad["digest"]
    recovered = run(data, 4, [(A, "error", "mismatch", [F], "45", [F])])
    assert recovered["audit"]["restored"] == 2
    assert len(set(original["label_ids"]) & set(recovered["label_ids"])) == 2


def test_new_ledger_legacy_abstention(data):
    assert run(data, 1, [(A, "clean", "match", [], None, [])], legacy=True)["label_ids"] == []
    assert not run(data, 2, [(B, "uncertain", "unknown", [], None, [])])["label_ids"]


@pytest.mark.parametrize(
    "decision,basis,refs",
    [
        ("clean", "match", []),
        ("clean", "violation", []),
        ("clean", "", []),
        ("error", "mismatch", [A]),
        ("error", "mismatch", [("visits", 8, "time")]),
        ("error", "mismatch", [("visits", 1, "bad")]),
        ("error", "mismatch", [("foreign", 1, "bad")]),
    ],
)
def test_bad_provenance_is_not_committed(data, decision, basis, refs):
    with pytest.raises(ValueError):
        run(data, 1, [(A, decision, basis, refs, None, [])])
    assert not data.active and not list(data.root.glob("*.json"))


def test_counterclaim_cannot_be_its_own_new_witness(data):
    old = (A, "error", "mismatch", [C], "12", [C])
    new = (A, "clean", "match", [F], None, [])
    first = run(data, 1, [old])
    second = run(data, 2, [new])
    assert set(first["label_ids"]) == set(second["revoked_ids"])
    assert not run(data, 3, [new])["label_ids"]
    assert not run(data, 4, [old])["label_ids"]
    restored = run(data, 5, [(A, "clean", "match", [E], None, [])])
    assert restored["counts"]["raw_clean"] == 1 and restored["audit"]["restored"] == 1


def test_disputed_replacement_does_not_revoke_raw(data):
    a = (A, "error", "mismatch", [C], "12", [C])
    b = (A, "error", "mismatch", [C], "45", [F])
    first = run(data, 1, [a])
    next_report = run(data, 2, [b])
    assert next_report["counts"] == {"raw_error": 1, "raw_clean": 0, "repaired_clean": 0}
    assert set(first["label_ids"]) == set(next_report["label_ids"] + next_report["revoked_ids"])
    assert run(data, 3, [b])["counts"]["repaired_clean"] == 0
    assert run(data, 4, [(A, "error", "mismatch", [C], "45", [E])])["counts"]["repaired_clean"] == 1


def test_previous_clean_source_cannot_prove_its_own_dependency(data):
    initial = run(data, 1, [(A, "clean", "match", [C], None, [])])
    result = run(data, 2, [(C, "clean", "match", [A], None, [])])
    assert result["audit"]["circular"] == 1
    assert result["label_ids"] == initial["label_ids"]


def test_repair_support_loss_only_revokes_dependent_label(data):
    first = run(data, 1, [(A, "error", "violation", [], "12", [C])])
    result = run(data, 2, [(C, "error", "violation", [], None, [])])
    assert result["counts"] == {"raw_error": 2, "raw_clean": 0, "repaired_clean": 0}
    assert len(set(first["label_ids"]) & set(result["label_ids"])) == 1
