"""Host-side cell review validation, combined decisions and training labels."""
from __future__ import annotations

import csv
import json
import math
from itertools import zip_longest
from tempfile import TemporaryDirectory
from pathlib import Path
from typing import Any


def _prediction_rows(path: Path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        required = {"table", "raw_row_index", "column", "dirty_score", "threshold", "prediction"}
        if not required.issubset(reader.fieldnames or []):
            raise ValueError("prediction columns are missing")
        for row in reader:
            key = (row["table"], int(row["raw_row_index"]), row["column"])
            if key[1] < 1:
                raise ValueError("invalid prediction coordinate")
            score, threshold = float(row["dirty_score"]), float(row["threshold"])
            if not all(math.isfinite(v) and 0 <= v <= 1 for v in (score, threshold)):
                raise ValueError("invalid prediction probability")
            predicted = int(row["prediction"])
            if predicted not in (0, 1) or predicted != int(score >= threshold):
                raise ValueError("inconsistent prediction probability and decision")
            yield key, score, threshold, predicted


def _predictions(path: Path) -> dict[tuple[str, int, str], dict[str, Any]]:
    result = {}
    for key, score, threshold, predicted in _prediction_rows(path):
        if key in result:
            raise ValueError("invalid or duplicate prediction coordinate")
        result[key] = {"score": score, "threshold": threshold, "prediction": predicted}
    return result


def _csv_files(root: Path) -> dict[str, Path]:
    files = {}
    for p in sorted(root.rglob("*.csv")):
        if p.is_symlink() or not p.is_file() or root not in p.resolve().parents:
            raise ValueError("table path must be a regular file within the input root")
        if not any(part.startswith(".") for part in p.relative_to(root).parts):
            files[p.relative_to(root).with_suffix("").as_posix()] = p
    if not files:
        raise ValueError("no CSV tables found")
    return files


def select_pseudo_cells(*, raw_dir: Path, repaired_dir: Path,
                        predictions_before: Path, predictions_after: Path,
                        output_dir: Path, train_passed: bool) -> dict[str, Any]:
    """Compare row-preserving tables and accept only confident, changed repairs.

    `train_passed` is a host replay result, never a claim read from Agent output.
    Actual old/new values stay in the host-private changes CSV, not the report.
    """
    raw, repaired = Path(raw_dir).resolve(), Path(repaired_dir).resolve()
    originals, corrections = _csv_files(raw), _csv_files(repaired)
    if originals.keys() != corrections.keys():
        raise ValueError("repair changed the set of input tables")
    before, after = _predictions(Path(predictions_before)), _predictions(Path(predictions_after))
    if before.keys() != after.keys():
        raise ValueError("repair prediction coordinates do not match")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=False)
    pseudo_path, changes_path = output / "pseudo_cells.csv", output / "repair_changes.csv"
    count = accepted = 0
    with pseudo_path.open("w", encoding="utf-8", newline="") as pf, changes_path.open("w", encoding="utf-8", newline="") as cf:
        pw = csv.DictWriter(pf, fieldnames=["table", "raw_row_index", "column", "label"])
        cw = csv.DictWriter(cf, fieldnames=["table", "raw_row_index", "column", "old_value", "new_value", "accepted"])
        pw.writeheader()
        cw.writeheader()
        for table, source in originals.items():
            with source.open(encoding="utf-8-sig", newline="") as a, corrections[table].open(encoding="utf-8-sig", newline="") as b:
                left, right = csv.DictReader(a), csv.DictReader(b)
                if left.fieldnames != right.fieldnames or not left.fieldnames or len(set(left.fieldnames)) != len(left.fieldnames):
                    raise ValueError("repair changed table columns")
                for row_index, (old, new) in enumerate(zip_longest(left, right), start=1):
                    if old is None or new is None:
                        raise ValueError("repair changed table row count")
                    if None in old or None in new or any(v is None for v in (*old.values(), *new.values())):
                        raise ValueError("malformed CSV row")
                    for column in left.fieldnames:
                        if old[column] == new[column]:
                            continue
                        key = table, row_index, column
                        count += 1
                        teacher = after.get(key)
                        trusted = bool(train_passed and before.get(key, {}).get("prediction") == 1 and teacher
                                       and teacher["prediction"] == 0 and teacher["score"] <= .1)
                        cw.writerow(dict(table=table, raw_row_index=row_index, column=column,
                                         old_value=old[column], new_value=new[column], accepted=int(trusted)))
                        if trusted:
                            pw.writerow(dict(table=table, raw_row_index=row_index, column=column, label=0))
                            accepted += 1
    report = {"status": "SUCCESS" if train_passed else "TRAIN_CHECK_FAILED",
              "changed_count": count, "accepted_count": accepted,
              "pseudo_cells": str(pseudo_path.resolve()), "changes": str(changes_path.resolve())}
    (output / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report


_REVIEW_COLUMNS = ("table", "raw_row_index", "column", "decision",
                   "original_value", "repaired_value", "repair_confirmed")


def _load_reviews(path: Path) -> dict:
    if path.is_symlink() or not path.is_file():
        raise ValueError("explicit cell review CSV is missing or is not a regular file")
    reviews = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(fields) != len(_REVIEW_COLUMNS) or set(fields) != set(_REVIEW_COLUMNS):
            raise ValueError("invalid cell review columns")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("malformed cell review row")
            key = (row["table"], int(row["raw_row_index"]), row["column"])
            if not key[0] or not key[2] or key[1] < 1 or key in reviews:
                raise ValueError("invalid or duplicate review coordinate")
            decision = row["decision"]
            if decision not in ("error", "clean", "uncertain") or row["repair_confirmed"] not in ("0", "1"):
                raise ValueError("invalid review decision or repair confirmation")
            reviews[key] = (decision, row["original_value"], row["repaired_value"], row["repair_confirmed"] == "1")
    return reviews


def _paired_cells(raw: Path, repaired: Path):
    originals, corrections = _csv_files(raw), _csv_files(repaired)
    if originals.keys() != corrections.keys():
        raise ValueError("repair changed the set of input tables")
    for table, path in originals.items():
        with (path.open(encoding="utf-8-sig", newline="") as a,
              corrections[table].open(encoding="utf-8-sig", newline="") as b):
            left, right = csv.DictReader(a, strict=True), csv.DictReader(b, strict=True)
            header = left.fieldnames or []
            columns = [name.strip() for name in header]  # Native graph column coordinates.
            if right.fieldnames != header or not columns or any(not name for name in columns) or len(set(columns)) != len(columns):
                raise ValueError("invalid or changed repair table columns")
            for index, (old, new) in enumerate(zip_longest(left, right), start=1):
                if old is None or new is None:
                    raise ValueError("repair changed table row count")
                if None in old or None in new or None in old.values() or None in new.values():
                    raise ValueError("malformed raw or repaired CSV row")
                for name, column in zip(header, columns):
                    yield (table, index, column), old[name], new[name]


def _with_graph_flags(cells, predictions):
    """Native graph output is in raw order. Buffer only out-of-order coordinates."""
    buffered = {}
    for key, old, new in cells:
        if key in buffered:
            yield key, old, new, buffered.pop(key)
            continue
        for coord, _, _, flag in predictions:
            if coord == key:
                yield key, old, new, flag
                break
            if coord in buffered:
                raise ValueError("duplicate graph prediction coordinate")
            buffered[coord] = flag
        else:
            raise ValueError("missing graph prediction for a raw cell")
    if buffered or next(predictions, None) is not None:
        raise ValueError("duplicate or extra graph prediction coordinate")


def select_reviewed_cells(*, raw_dir: Path, repaired_dir: Path, predictions_before: Path,
                          reviews_path: Path, output_dir: Path, train_passed: bool | None) -> dict[str, Any]:
    """Resolve explicit Agent decisions on the raw cells and select view-specific labels.

    Detection decisions apply to the input, including errors without a known repair.
    Training is gated by Train replay. The raw graph decision never vetoes a review.
    """
    reviews = _load_reviews(Path(reviews_path))
    reviewed_count = len(reviews)
    output = Path(output_dir).resolve()
    if output.exists():
        raise ValueError("review output must be a fresh directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    pseudo_counts = {"raw_error": 0, "raw_clean": 0, "repaired_clean": 0}
    outcomes = {"graph_error_confirmed": 0, "graph_alarm_rejected": 0, "graph_miss_found": 0,
                "graph_clean_confirmed": 0, "uncertain": 0, "unreviewed": 0}
    coverage = {"total": 0, "reviewed": 0, "decided": 0, "abstained": 0, "uncertain": 0, "unreviewed": 0}
    total = changed_count = 0
    with TemporaryDirectory(dir=output.parent) as temp:
        # Publish only after every row, including the last, has been checked.
        staged = Path(temp) / "validated"
        staged.mkdir(mode=0o700)
        cells = _paired_cells(Path(raw_dir).resolve(), Path(repaired_dir).resolve())
        predictions = _prediction_rows(Path(predictions_before))
        with ((staged / "pseudo_cells.csv").open("w", encoding="utf-8", newline="") as labels,
              (staged / "combined_predictions.csv").open("w", encoding="utf-8", newline="") as decisions):
            pw, cw = csv.writer(labels), csv.writer(decisions)
            pw.writerow(["table", "raw_row_index", "column", "view", "label"])
            cw.writerow(["table", "raw_row_index", "column", "prediction", "decision_source",
                         "graph_prediction", "repair_applied", "repaired_value"])
            for key, old, new, graph_flag in _with_graph_flags(cells, predictions):
                review = reviews.pop(key, None)
                decision = "unreviewed"
                confirmed = False
                if review is not None:
                    decision, reported_old, reported_new, confirmed = review
                    if (reported_old, reported_new) != (old, new):
                        raise ValueError("review values do not match original and repaired cells")
                changed = old != new
                if confirmed != changed or (changed and decision != "error"):
                    raise ValueError("changed cell requires an explicit error decision and a confirmed repair")

                total += 1
                changed_count += int(changed)
                explicit = decision in ("error", "clean")
                time_field = key[0] == "icu/chartevents" and key[2] == "charttime"
                if explicit:
                    flag = int(decision == "error")
                    source = "agent_" + decision
                    if flag:
                        outcome = "graph_error_confirmed" if graph_flag else "graph_miss_found"
                    else:
                        outcome = "graph_alarm_rejected" if graph_flag else "graph_clean_confirmed"
                    if train_passed:
                        pw.writerow([*key, "raw", flag])
                        pseudo_counts["raw_" + decision] += 1
                        if confirmed:
                            pw.writerow([*key, "repaired", 0])
                            pseudo_counts["repaired_clean"] += 1
                else:
                    outcome = decision
                    if time_field:
                        flag, source = "", "agent_" + decision
                    else:
                        flag, source = graph_flag, "graph_" + decision
                outcomes[outcome] += 1
                if time_field:
                    coverage["total"] += 1
                    coverage["reviewed"] += int(review is not None)
                    coverage["decided" if explicit else "abstained"] += 1
                    if not explicit:
                        coverage[decision] += 1
                # Keep only changed values. The separate flag distinguishes a
                # confirmed repair to an empty CSV field from an unchanged cell.
                cw.writerow([*key, flag, source, graph_flag, int(changed), new if changed else ""])
        if reviews:
            raise ValueError("review references a missing raw cell")
        status = "INFERENCE_ONLY" if train_passed is None else ("SUCCESS" if train_passed else "TRAIN_CHECK_FAILED")
        report = {"status": status,
                  "cell_count": total, "reviewed_count": reviewed_count, "changed_count": changed_count,
                  "accepted_count": sum(pseudo_counts.values()), "pseudo_counts": pseudo_counts,
                  "review_outcomes": outcomes, "charttime_coverage": coverage,
                  "pseudo_cells": str(output / "pseudo_cells.csv"),
                  "combined_predictions": str(output / "combined_predictions.csv")}
        (staged / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        staged.rename(output)
    return report
