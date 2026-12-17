"""Host-only scoring for the single selected result of a formal graph Val round."""
from __future__ import annotations

import csv
import sqlite3
from pathlib import Path

from scoring.score_joint_cells import score_split
from workflow.harness_evaluation import public_feedback_from_equal_weight_report


COMPONENTS = ("schema_f1", "key_structure_f1", "row_aligned_cell_f1", "exact_row_f1")
RATES = ("precision", "recall", "f1")


def _rates(metrics: dict, names: tuple[str, ...]) -> dict:
    # Undefined ratios are different from a measured zero.
    return {name: round(metrics[name], 3) if metrics.get(name) is not None else None for name in names}


def validation_paths(raw: Path, clean_split: Path) -> tuple[Path, Path]:
    raw, clean_split = raw.resolve(), clean_split.resolve()
    if (raw.name != "raw" or raw.parent.name not in {"val", "validation"}
            or clean_split.name not in {"val", "validation"}):
        raise ValueError("cell feedback requires validation splits")
    return raw, clean_split


def score_validation_cells(raw: Path, clean_split: Path | None, predictions: Path) -> dict:
    """Only the host sees truth, alignment, counts and evidence digests."""
    if clean_split is None:
        return {"status": "NOT_CONFIGURED"}
    raw, clean_split = validation_paths(raw, clean_split)
    try:
        return score_split(raw.parent, clean_split, evidence=predictions)
    except (OSError, ValueError, KeyError, csv.Error, sqlite3.Error) as exc:
        # Keep optional metrics out of the selection, adaptation and patience logic.
        return {"status": "UNAVAILABLE", "error_type": type(exc).__name__}


def public_graph_feedback(report: dict, cells: dict, *, round_index: int, best_score: float,
                          promoted: bool) -> dict:
    """Add only four target-table scores and six whole-split error rates."""
    feedback = public_feedback_from_equal_weight_report(
        report, round_index=round_index, best_score=best_score, promoted=promoted, restored_best=False)
    feedback["score_components"] = _rates(report["metrics"], COMPONENTS)
    for public, private in zip(feedback["files"], report["file_reports"], strict=True):
        public["score_components"] = _rates(private["metrics"], COMPONENTS)

    group = cells["groups"]["all"] if cells["status"] == "PASS" else {}
    feedback["error_metrics_status"] = cells["status"]
    feedback["error_metrics_scope"] = "validation_original_cells_combined"
    feedback["error_detection"] = _rates(group.get("combined", {}), RATES)
    feedback["error_repair"] = _rates(group.get("repair", {}), RATES)
    return feedback
