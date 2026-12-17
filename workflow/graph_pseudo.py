"""Validate reviews and combine flags. Only EvidenceLedger may authorize training."""
from __future__ import annotations

import csv
import hashlib
import json
import math
from graphlib import CycleError, TopologicalSorter
from itertools import chain, zip_longest
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, NamedTuple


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


_REVIEW_COLUMNS = ("table", "raw_row_index", "column", "decision",
                   "original_value", "repaired_value", "repair_confirmed")


_TRACE_COLUMNS = _REVIEW_COLUMNS + ("review_version", "rule_id", "trigger", "basis",
                                    "check_result", "sources", "repair_sources")


class ReviewFormatError(ValueError):
    """Messages must be fixed strings without clinical data or file paths."""


class Reviews(dict):
    """Keep the original four-value review ABI separate from evidence metadata."""
    def __init__(self, traced):
        super().__init__()
        self.version = 2 if traced else 1
        self.traces = {}
        self.required = set()


class Trace(NamedTuple):
    rule: str
    trigger: str
    basis: str
    result: str
    sources: tuple
    repair_sources: tuple


def _references(value, cell):
    try:
        items = json.loads(value)
    except (ValueError, RecursionError):
        raise ReviewFormatError("expected a JSON array of source cells") from None
    if not isinstance(items, list):
        raise ReviewFormatError("expected an array of source cells")
    refs = set()
    for item in items:
        if (not isinstance(item, list) or len(item) != 3 or type(item[1]) is not int or item[1] < 1
                or not all(isinstance(x, str) and x for x in (item[0], item[2]))):
            raise ReviewFormatError("invalid source cell")
        ref = tuple(item)
        if ref == cell or ref in refs:
            raise ReviewFormatError("self-reference or duplicate source")
        refs.add(ref)
    return tuple(sorted(refs))


def _trace(row, cell):
    decision = row["decision"]
    basis = row["basis"]
    if (row["review_version"] != "2" or not row["rule_id"].strip()
            or not row["check_result"].strip() or row["trigger"] not in ("alarm", "rule", "both")
            or basis not in {"clean": ("match",), "error": ("violation", "mismatch"),
                             "uncertain": ("unknown",)}[decision]):
        raise ReviewFormatError("invalid review version, rule, trigger, result or evidence type")
    sources = _references(row["sources"], cell)
    fixes = _references(row["repair_sources"], cell)
    if basis in ("match", "mismatch") and not sources:
        raise ReviewFormatError("comparison needs concrete source cells")
    if fixes and row["repair_confirmed"] != "1":
        raise ReviewFormatError("unexpected replacement evidence")
    return Trace(row["rule_id"], row["trigger"], basis, row["check_result"], sources, fixes)


def _load_reviews(path: Path, *, retain_traces=True) -> Reviews:
    if path.is_symlink() or not path.is_file():
        raise ReviewFormatError("explicit cell review CSV is missing or is not a regular file")
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle, strict=True)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or set(fields) not in (set(_REVIEW_COLUMNS), set(_TRACE_COLUMNS)):
            raise ReviewFormatError("invalid cell review columns")
        reviews = Reviews("review_version" in fields)
        for row in reader:
            if None in row or None in row.values():
                raise ReviewFormatError("malformed cell review row")
            key = (row["table"], int(row["raw_row_index"]), row["column"])
            if not key[0] or not key[2] or key[1] < 1 or key in reviews:
                raise ReviewFormatError("invalid or duplicate review coordinate")
            decision = row["decision"]
            if decision not in ("error", "clean", "uncertain") or row["repair_confirmed"] not in ("0", "1"):
                raise ReviewFormatError("invalid review decision or repair confirmation")
            reviews[key] = (decision, row["original_value"], row["repaired_value"], row["repair_confirmed"] == "1")
            if reviews.version == 2:
                trace = _trace(row, key)
                if retain_traces:
                    reviews.traces[key] = trace
                reviews.required.update(trace.sources)
                reviews.required.update(trace.repair_sources)
    return reviews


def _row_token(row):
    return hashlib.blake2b(json.dumps(list(row.values()), ensure_ascii=False).encode(), digest_size=16).digest()


def _paired_rows(raw: Path, repaired: Path):
    """Validate raw alignment, including permutations disguised as reviewed edits.

    Only changed rows need tokens. An exact swap or longer permutation forms a
    cycle among their values. A one-way correction making a duplicate is legal.
    """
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
            # Most changed rows in a full Test have only one successor.
            # Store that edge directly rather than allocating a set per row.
            changed, branches = {}, set()
            for index, (old, new) in enumerate(zip_longest(left, right), start=1):
                if old is None or new is None:
                    raise ValueError("repair changed table row count")
                if None in old or None in new or None in old.values() or None in new.values():
                    raise ValueError("malformed raw or repaired CSV row")
                if old != new:
                    before, after = _row_token(old), _row_token(new)
                    if changed.setdefault(before, after) != after:
                        branches.add((before, after))
                if header != columns:
                    old, new = dict(zip(columns, old.values())), dict(zip(columns, new.values()))
                yield table, index, old, new
            graph = TopologicalSorter()
            for before, after in chain(changed.items(), branches):
                if after in changed:
                    graph.add(after, before)
            try:
                graph.prepare()
            except CycleError:
                raise ValueError("repair permuted raw rows") from None


def _paired_cells(raw: Path, repaired: Path):
    for table, index, old, new in _paired_rows(raw, repaired):
        for column in old:
            yield (table, index, column), old[column], new[column]


def _check_review(review, old, new):
    decision, reported_old, reported_new, confirmed = review
    if (reported_old, reported_new) != (old, new):
        raise ValueError("review values do not match original and repaired cells")
    if confirmed != (old != new) or (confirmed and decision != "error"):
        raise ValueError("changed cell requires an explicit error decision and a confirmed repair")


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
    """Resolve explicit Agent reviews and graph flags on the original raw cells.

    Detection decisions apply to the input, including errors without a known repair.
    The legacy train_passed flag never authorizes labels. The host verifies
    separate training evidence outside inference and frozen replay.
    """
    reviews = _load_reviews(Path(reviews_path), retain_traces=False)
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
                reviews.required.discard(key)
                review = reviews.pop(key, None)
                decision = "unreviewed"
                if review is not None:
                    _check_review(review, old, new)
                    decision = review[0]
                elif old != new:
                    raise ValueError("changed cell requires an explicit error decision and a confirmed repair")
                changed = old != new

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
        if reviews or reviews.required:
            raise ReviewFormatError("review or source references a missing raw cell")
        status = "INFERENCE_ONLY"
        report = {"status": status, "review_version": reviews.version,
                  "cell_count": total, "reviewed_count": reviewed_count, "changed_count": changed_count,
                  "accepted_count": sum(pseudo_counts.values()), "pseudo_counts": pseudo_counts,
                  "review_outcomes": outcomes, "charttime_coverage": coverage,
                  "pseudo_cells": str(output / "pseudo_cells.csv"),
                  "combined_predictions": str(output / "combined_predictions.csv")}
        (staged / "report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        staged.rename(output)
    return report
