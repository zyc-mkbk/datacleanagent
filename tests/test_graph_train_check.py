"""No model or patient material. Mirror the twelve configured K29 target paths."""
import csv
import json
from pathlib import Path

import pytest

from agent.graph_val_runner import train_replay_passed
from workflow.harness_evaluation import load_evaluation_manifest, score_equal_weight_reference_directory


def synthetic_reports(tmp_path, change):
    manifest = Path(__file__).resolve().parents[1] / "evaluation_manifests/k29_gastritis_duodenitis_v3_1.json"
    names = json.loads(manifest.read_text())["files"]
    assert len(names) == 12
    for name, entry in names.items():
        for folder in ("reference", "result"):
            header = list(entry["key_columns"]) + ["detail"]
            rows = [[str(i)] * len(header) for i in (1, 2)]
            target = tmp_path / folder / name
            if folder == "result" and name == "admissions.csv":
                if change == "wrong_value":
                    rows[1][-1] = "insurance-mismatch"
                elif change == "wrong_key":
                    rows[1][0] = rows[0][0]
                elif change == "missing_row":
                    rows.pop()
                elif change == "missing_table":
                    continue
                elif change == "wrong_directory":
                    target = target.parent / "wrong" / target.name
                elif change == "wrong_order":
                    header.reverse()
                elif change == "missing_column":
                    header.pop()
                    rows = [r[:-1] for r in rows]
            target.parent.mkdir(exist_ok=True, parents=True)
            with target.open("w", newline="") as stream:
                csv.writer(stream).writerows([header, *rows])
    keys = load_evaluation_manifest(manifest, tmp_path / "reference")
    return score_equal_weight_reference_directory(tmp_path / "result", tmp_path / "reference", keys)


@pytest.mark.parametrize("case", ["wrong_value", "missing_row", "wrong_key"])
def test_train_quality_is_not_a_veto(tmp_path, case):
    report = synthetic_reports(tmp_path, case)
    assert report["metrics"]["composite_score"] < 1
    assert train_replay_passed(report)


@pytest.mark.parametrize("case", ["missing_table", "wrong_order", "missing_column", "wrong_directory"])
def test_train_rejects_structural_problems(tmp_path, case):
    assert not train_replay_passed(synthetic_reports(tmp_path, case))


def test_exact_train(tmp_path):
    assert train_replay_passed(synthetic_reports(tmp_path, "exact"))
