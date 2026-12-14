"""Small synthetic tables. No datasets, model, or hidden answer files."""
import csv
import json
from pathlib import Path

import pytest

from workflow.graph_evidence import EvidenceLedger
from workflow.graph_pseudo import _REVIEW_COLUMNS, select_reviewed_cells
from workflow.graph_replay import tree_sha256

CHART = "icu/chartevents"
INPUT = "icu/inputevents"
ADMIT = "hosp/admissions"
ICU = "icu/icustays"
WRONG = (CHART, 1, "subject_id")
DATE = (CHART, 1, "charttime")
SUPPORT = (INPUT, 1, "subject_id")


def write(path, rows):
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        csv.writer(out).writerows(rows)


def read(path):
    with Path(path).open(newline="", encoding="utf-8-sig") as inp:
        return list(csv.reader(inp))


@pytest.fixture
def tables(tmp_path):
    raw = tmp_path / "raw"
    write(raw / f"{ADMIT}.csv", [["subject_id", "hadm_id", "admittime"],
                                ["17", "27", "2023-02-29 08:03:00"]])
    write(raw / f"{ICU}.csv", [["subject_id", "hadm_id", "stay_id"], ["17", "27", "37"]])
    write(raw / f"{CHART}.csv", [
        ["subject_id", "hadm_id", "stay_id", "charttime", "valuenum"],
        ["87", "27", "37", "2024-02-30 00:00:00", "bad"],
        ["17", "27", "37", "2024-02-29 00:00:00", "ok"],
    ])
    write(raw / f"{INPUT}.csv", [["subject_id", "hadm_id", "stay_id"], ["17", "27", "37"]])
    return raw


def submission(raw, i, decisions):
    root = raw.parent / f"turn{i}"
    reviews = root / "reviews.csv"
    repaired = root / "repaired"
    lines = [list(_REVIEW_COLUMNS)]
    for source in raw.rglob("*.csv"):
        rows = read(source)
        rel = source.relative_to(raw)
        for cell, action in decisions.items():
            table, n, name = cell
            if f"{table}.csv" != str(rel):
                continue
            col = rows[0].index(name)
            original = rows[n][col]
            decision, new = action if isinstance(action, tuple) else (action, original)
            lines.append([*cell, decision, original, new, int(new != original)])
            rows[n][col] = new
        write(repaired / rel, rows)
    write(reviews, lines)
    return reviews, repaired, root / "evidence"


def commit(ledger, i, decisions):
    return ledger.update(i, *submission(ledger.raw, i, decisions))


def labels(report):
    header, *rows = read(report["pseudo_cells"])
    assert header == ["table", "raw_row_index", "column", "view", "label"]
    assert len(rows) == len(set(report["label_ids"]))
    return {((t, int(i), c), view, int(y)) for t, i, c, view, y in rows}


def test_two_rules_and_view_binding(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    assert ledger.raw_digest == tree_sha256(tables)
    result = commit(ledger, 1, {
        WRONG: ("error", "17"), DATE: ("error", "2024-02-28 00:00:00"),
        (ADMIT, 1, "admittime"): "error", (CHART, 1, "valuenum"): ("error", "invented"),
        (CHART, 2, "charttime"): "clean", SUPPORT: "clean",
    })
    assert labels(result) == {
        (WRONG, "raw", 1), (WRONG, "repaired", 0), (DATE, "raw", 1),
        ((ADMIT, 1, "admittime"), "raw", 1), (SUPPORT, "raw", 0),
    }
    assert result["counts"] == {"raw_error": 3, "raw_clean": 1, "repaired_clean": 1}
    assert result["audit"]["unverified_repairs"] == 2
    assert all(type(x) is int for x in result["audit"].values())
    view = Path(result["repaired_root"])
    assert read(view / f"{CHART}.csv")[1] == ["17", "27", "37", "2024-02-30 00:00:00", "bad"]
    manifest = json.loads((ledger.root / "round_0001.json").read_text())
    assert manifest["repaired_sha256"] == tree_sha256(view)
    assert manifest["raw_sha256"] == tree_sha256(tables)
    assert "invented" not in json.dumps(manifest)
    assert "2024-02-30" not in json.dumps(manifest)
    for i, decisions in enumerate([{}, {WRONG: "uncertain"}, {(ICU, 1, "hadm_id"): "uncertain"},
                                  {DATE: "error", WRONG: ("error", "17")}], 2):
        rerun = commit(ledger, i, decisions)
        assert rerun["digest"] == result["digest"] and rerun["label_ids"] == result["label_ids"]
        assert not rerun["revoked_ids"] and labels(rerun) == labels(result)
        assert tree_sha256(Path(rerun["repaired_root"])) == manifest["repaired_sha256"]


def test_opposite_judgment_pauses_until_new_independent_evidence(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    good = {WRONG: ("error", "17")}
    first = commit(ledger, 1, good)
    conflict = commit(ledger, 2, {WRONG: "clean"})
    assert set(conflict["revoked_ids"]) == set(first["label_ids"])
    assert labels(conflict) == set()
    assert commit(ledger, 3, good)["digest"] == conflict["digest"]
    assert not commit(ledger, 4, {**good, SUPPORT: "error"})["label_ids"]
    restored = commit(ledger, 5, {**good, SUPPORT: "clean"})
    assert restored["audit"]["restored"] == 2
    assert set(first["label_ids"]).isdisjoint(restored["label_ids"])
    assert labels(restored) == labels(first) | {(SUPPORT, "raw", 0)}
    assert commit(ledger, 6, {**good, SUPPORT: "clean"})["digest"] == restored["digest"]


def test_existing_corroboration_cannot_restore_suspended_claims(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    old = {WRONG: ("error", "17"), SUPPORT: "clean", DATE: "error"}
    commit(ledger, 1, old)
    commit(ledger, 2, {WRONG: "clean", DATE: "clean"})
    assert labels(commit(ledger, 3, old)) == {(SUPPORT, "raw", 0)}


def test_same_coordinate_different_replacement_revokes_only_repair(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    first = commit(ledger, 1, {WRONG: ("error", "17")})
    conflict = commit(ledger, 2, {WRONG: ("error", "777")})
    assert labels(conflict) == {(WRONG, "raw", 1)}
    assert set(first["label_ids"]) - set(conflict["label_ids"]) == set(conflict["revoked_ids"])
    assert len(conflict["revoked_ids"]) == 1
    assert labels(commit(ledger, 3, {WRONG: ("error", "17")})) == labels(conflict)


@pytest.mark.parametrize("change", ["duplicate", "ambiguous", "mismatch", "missing", "edited_anchor"])
def test_ambiguous_or_compromised_parent_does_not_license_label(tables, change):
    path = tables / f"{ICU}.csv"
    header, row = read(path)
    decisions = {WRONG: ("error", "17")}
    if change == "duplicate":
        write(path, [header, row, row])
    elif change == "ambiguous":
        write(path, [header, row, ["99", "27", "37"]])
    elif change == "mismatch":
        write(path, [header, ["99", "27", "37"]])
    elif change == "missing":
        write(path, [header, ["17", "27", ""]])
    else:
        decisions[ICU, 1, "stay_id"] = ("error", "999")
    result = commit(EvidenceLedger(tables, tables.parent / "private"), 1, decisions)
    assert not result["label_ids"]


def test_invalid_clock_and_unsupported_formats_never_create_clean_labels(tables):
    path = tables / f"{CHART}.csv"
    write(path, [["charttime"], ["0000-00-00"], [""], ["2024-02-29"], ["unknown"], ["2024-02-30"]])
    ledger = EvidenceLedger(tables, tables.parent / "private")
    report = commit(ledger, 1, {(CHART, i, "charttime"): "error" for i in range(1, 6)})
    assert labels(report) == {((CHART, 5, "charttime"), "raw", 1)}


def test_failed_attempt_does_not_publish_or_mutate_ledger(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    reviews, repaired, output = submission(tables, 1, {WRONG: ("error", "17")})
    header, line = read(reviews)
    line[4] = "tampered"
    write(reviews, [header, line])
    with pytest.raises(ValueError, match="values"):
        ledger.update(1, reviews, repaired, output)
    assert ledger.round == 0 and not output.exists()
    first = commit(ledger, 1, {WRONG: ("error", "17")})
    with pytest.raises(ValueError, match="order"):
        commit(ledger, 1, {})
    write(tables / "new.csv", [["field"]])
    with pytest.raises(ValueError, match="original Val view changed"):
        commit(ledger, 2, {})
    assert ledger.round == 1 and set(first["label_ids"]) == {x.id for x in ledger.active.values()}


def infer(tmp_path, raw, corrected):
    write(tmp_path / "raw/t.csv", [["x"], *[[v] for v in raw]])
    write(tmp_path / "repaired/t.csv", [["x"], *[[v] for v in corrected]])
    write(tmp_path / "reviews.csv", [_REVIEW_COLUMNS, *[
        ["t", i, "x", "error", old, new, 1] for i, (old, new) in enumerate(zip(raw, corrected), 1)
        if old != new
    ]])
    write(tmp_path / "pred.csv", [["table", "raw_row_index", "column", "dirty_score", "threshold", "prediction"],
                                  *[["t", i, "x", .1, .5, 0] for i in range(1, len(raw)+1)]])
    return select_reviewed_cells(raw_dir=tmp_path / "raw", repaired_dir=tmp_path / "repaired",
                                 predictions_before=tmp_path / "pred.csv", reviews_path=tmp_path / "reviews.csv",
                                 output_dir=tmp_path / "result", train_passed=True)


@pytest.mark.parametrize("corrected", [["b", "a", "c", "e"], ["b", "c", "a", "d"]])
def test_reject_swaps_even_if_each_edit_is_explicitly_reviewed(tmp_path, corrected):
    with pytest.raises(ValueError, match="permuted"):
        infer(tmp_path, ["a", "b", "c", "d"], corrected)
    assert not (tmp_path / "result").exists()


def test_ordinary_one_way_edit_retains_combined_signal_but_cannot_authorize_training(tmp_path):
    result = infer(tmp_path, ["a", "b"], ["b", "b"])
    assert result["changed_count"] == result["review_outcomes"]["graph_miss_found"] == 1
    assert result["accepted_count"] == 0
    assert len(read(result["pseudo_cells"])) == 1
    assert read(result["combined_predictions"])[1][3:] == ["1", "agent_error", "0", "1", "b"]


def test_losing_new_support_also_withdraws_restored_versions(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    good = {WRONG: ("error", "17")}
    commit(ledger, 1, good)
    commit(ledger, 2, {WRONG: "clean"})
    restored = commit(ledger, 3, {**good, SUPPORT: "clean"})
    assert len(restored["label_ids"]) == 3
    withdrawn = commit(ledger, 4, {SUPPORT: "error"})
    assert set(withdrawn["revoked_ids"]) == set(restored["label_ids"])
    assert not withdrawn["label_ids"]
    assert not commit(ledger, 5, {**good, SUPPORT: "clean"})["label_ids"]


def test_inconsistent_event_table_cannot_resolve_dispute(tables):
    path = tables / f"{INPUT}.csv"
    header, row = read(path)
    write(path, [header, row, ["78", "27", "37"]])
    ledger = EvidenceLedger(tables, tables.parent / "private")
    commit(ledger, 1, {WRONG: "error"})
    commit(ledger, 2, {WRONG: "clean"})
    invalid = commit(ledger, 3, {WRONG: ("error", "17"), SUPPORT: "clean"})
    assert labels(invalid) == {(SUPPORT, "raw", 0)}
    assert invalid["audit"]["restored"] == 0


def test_only_explicit_parent_dispute_revokes_existing_evidence(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    good = commit(ledger, 1, {WRONG: ("error", "17")})
    ambiguous = commit(ledger, 2, {(ICU, 1, "subject_id"): "uncertain"})
    assert ambiguous["digest"] == good["digest"]
    disputed = commit(ledger, 3, {(ICU, 1, "subject_id"): "error"})
    assert set(disputed["revoked_ids"]) == set(good["label_ids"])
    assert not disputed["label_ids"]


def test_duplicate_rows_cannot_hide_a_permutation(tmp_path):
    with pytest.raises(ValueError, match="permuted"):
        infer(tmp_path, ["a", "a", "b"], ["c", "b", "a"])


def test_unverified_replacement_cannot_become_a_clean_example(tables):
    ledger = EvidenceLedger(tables, tables.parent / "private")
    bad = commit(ledger, 1, {WRONG: ("error", "888")})
    assert labels(bad) == {(WRONG, "raw", 1)}
    good = commit(ledger, 2, {WRONG: ("error", "17")})
    assert labels(good) == {(WRONG, "raw", 1), (WRONG, "repaired", 0)}
    assert set(bad["label_ids"]) < set(good["label_ids"]) and not good["revoked_ids"]
    assert read(Path(good["repaired_root"]) / f"{CHART}.csv")[1][0] == "17"
