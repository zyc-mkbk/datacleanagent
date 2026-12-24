"""Host-only scoring for the single selected result of a formal graph Val round."""
from __future__ import annotations

from collections import Counter, deque
import csv
import sqlite3
from pathlib import Path

from graph.profiles import graph_profile
from scoring.final import score_final
from scoring.final_truth import aligned_tables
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


def validate_final_inputs(cfg) -> None:
    """Validate the registered tier and drain alignment before any model calls."""
    from benchmarks.profiles import PROFILES, digest
    if cfg.validation_clean_split is None:
        raise ValueError("MIMIC final scoring requires validation_clean_split or --clean-root")
    spec = PROFILES[cfg.benchmark_profile]
    dataset = cfg.validation_raw.parents[1]
    if ((graph_profile(cfg.benchmark_profile).label != "K29" and dataset.name != Path(spec["dataset"]).name)
            or cfg.validation_raw != dataset / "validation/raw" or cfg.train_raw != dataset / "train/raw"
            or cfg.train_reference != dataset / "train/reference" or cfg.validation_gold != dataset / "validation/reference"
            or digest(dataset / spec["dataset_manifest"]) != spec["dataset_manifest_sha256"]
            or digest(cfg.evaluation_manifest) != spec["evaluation_manifest_sha256"]
            or any(digest(dataset / s / "keys.csv") != spec["keys_sha256"][s] for s in ("train", "validation"))):
        raise ValueError("MIMIC Train/Val inputs or manifests do not match the selected tier")
    for _, _, _, rows in aligned_tables(cfg.validation_raw.parent, cfg.validation_clean_split,
                                        cfg.validation_gold, Counter()):
        deque(rows, maxlen=0)


def score_validation_cells(raw: Path, clean_split: Path | None, predictions: Path, *,
                           reference: Path | None = None) -> dict:
    """Only the host sees truth, alignment, counts and evidence digests."""
    # Registered MIMIC runs pass the locked reference explicitly. Keep the small
    # non-MIMIC smoke harness on its original contract.
    final = (reference is not None or raw.parent.parent.name.endswith("_mimicrawerror")
             or (raw.parent / "mimic_native_error_log.csv").is_file())
    scope = {"caliber": "final"} if final else {}
    if clean_split is None:
        return {"status": "NOT_CONFIGURED", **scope}
    raw, clean_split = validation_paths(raw, clean_split)
    try:
        if final:
            return score_final(raw.parent, clean_split, evidence=predictions, reference=reference)
        return score_split(raw.parent, clean_split, evidence=predictions)
    except (OSError, ValueError, KeyError, csv.Error, sqlite3.Error) as exc:
        # Keep optional metrics out of the selection, adaptation and patience logic.
        return {"status": "UNAVAILABLE", "error_type": type(exc).__name__, **scope}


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
    feedback["error_metrics_scope"] = cells.get("caliber", "validation_original_cells_combined")
    detection = "detection" if cells.get("caliber") == "final" else "combined"
    feedback["error_detection"] = _rates(group.get(detection, {}), RATES)
    feedback["error_repair"] = _rates(group.get("repair", {}), RATES)
    return feedback
