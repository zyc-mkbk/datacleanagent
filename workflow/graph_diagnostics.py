"""Host-only Val diagnostics. No training, model calls, or writes to the winning run."""

from __future__ import annotations

from collections import Counter, defaultdict
import csv
import hashlib
from pathlib import Path
import random
import shutil
from tempfile import TemporaryDirectory
import time

from workflow.graph_pseudo import _load_reviews, _prediction_rows
from workflow.graph_replay import snapshot_code, tree_sha256


def _sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _scores(report):
    return {r["relative_path"]: r["metrics"]["file_score"] for r in report["file_reports"]}


def compare_outputs(before, after, old_score, new_score):
    """Only explicit decisions and actual edits count. Ignore combined fallback flags."""
    left = _load_reviews(before / "agent_reviews.csv")
    right = _load_reviews(after / "agent_reviews.csv")
    stats = Counter(
        review_added=0,
        review_removed=0,
        decision_changed=0,
        evidence_changed=0,
        trigger_changed=0,
        repair_added=0,
        repair_removed=0,
        replacement_changed=0,
    )
    for cell in left.keys() | right.keys():
        old, new = left.get(cell), right.get(cell)
        if not old:
            stats["review_added"] += 1
        elif not new:
            stats["review_removed"] += 1
        else:
            stats["decision_changed"] += old[0] != new[0]
            a, b = left.traces.get(cell), right.traces.get(cell)
            if a and b:
                stats["trigger_changed"] += a.trigger != b.trigger
                stats["evidence_changed"] += a._replace(trigger="") != b._replace(trigger="")
        was, now = bool(old and old[3]), bool(new and new[3])
        stats["repair_added"] += now and not was
        stats["repair_removed"] += was and not now
        stats["replacement_changed"] += was and now and old[2] != new[2]
    old_tables, new_tables = _scores(old_score), _scores(new_score)
    if old_tables.keys() != new_tables.keys():
        raise ValueError("incompatible target sets")
    changed = [name for name in old_tables if _sha(before / "result" / name) != _sha(after / "result" / name)]
    modified = sum(stats[k] for k in ("repair_added", "repair_removed", "replacement_changed"))
    reviewed = sum(
        stats[k] for k in ("review_added", "review_removed", "decision_changed", "evidence_changed")
    )
    effect = "REPAIR_CHANGED" if modified else "REVIEW_ONLY" if reviewed else "NO_OBSERVED_CHANGE"
    return {
        **stats,
        "effect": effect,
        "changed_tables": changed,
        "table_score_delta": {k: new_tables[k] - v for k, v in old_tables.items()},
        "score_delta": new_score["metrics"]["composite_score"] - old_score["metrics"]["composite_score"],
    }


def sample_predictions(path, reviews_path, seed, per_group=16):
    """Bounded reservoir per (flag, explicit verdict), never selected by Gold."""
    rng = random.Random(seed)
    reviews = _load_reviews(reviews_path)
    groups, counts = defaultdict(list), Counter()
    for cell, score, threshold, flag in _prediction_rows(path):
        if not 0 < threshold < 1:
            continue
        verdict = reviews[cell][0] if cell in reviews else "unreviewed"
        name = f"{flag}_{verdict}"
        counts[name] += 1
        group = groups[name]
        if len(group) < per_group:
            group.append(cell)
        else:
            k = rng.randrange(counts[name])
            if k < per_group:
                group[k] = cell
    return {cell for group in groups.values() for cell in group}, {k: len(v) for k, v in groups.items()}


def perturb(path, out, sample, cross):
    """Modify only an isolated copy. Keep scores and binary flags consistent."""
    touched = 0
    with (
        path.open(encoding="utf-8-sig", newline="") as src,
        out.open("x", newline="", encoding="utf-8") as dest,
    ):
        reader = csv.DictReader(src)
        writer = csv.DictWriter(dest, fieldnames=reader.fieldnames)
        writer.writeheader()
        for row in reader:
            key = (row["table"], int(row["raw_row_index"]), row["column"])
            if key in sample:
                t, old = float(row["threshold"]), float(row["dirty_score"])
                flag = int(row["prediction"]) ^ int(cross)
                score = t + (1 - t) / 2 if flag else t / 2
                if score == old:
                    score = 1.0 if flag else 0.0
                if int(score >= t) != flag:
                    raise ValueError("cannot represent perturbation")
                row.update(dirty_score=repr(score), prediction=str(flag))
                touched += 1
            writer.writerow(row)
    if touched != len(sample):
        raise ValueError("prediction sample mismatch")


async def diagnose(*, root, code, code_hash, raw, predictions, baseline, score, seed, replay):
    """Run offline copies after selection. 'replay' scores the normal pipeline only."""
    start = time.monotonic()
    root.mkdir(mode=0o700, exist_ok=False)
    report = {"seed": seed, "code_sha256": code_hash, "runs": {}, "status": "FAILED"}
    try:
        original_hash = _sha(predictions)
        report["predictions_sha256"] = original_hash
        sample, groups = sample_predictions(predictions, baseline / "agent_reviews.csv", seed)
        report.update(sampled=len(sample), groups=groups)
        if not sample:
            report["status"] = "NO_ELIGIBLE_CELLS"
            return report
        with TemporaryDirectory(dir=root) as temp:
            temp = Path(temp)
            source = temp / "code"
            if snapshot_code(code, source) != code_hash:
                raise ValueError("code differs from selected version")
            original = temp / "original.csv"
            shutil.copyfile(predictions, original)
            # The completed, reproduced Val run is the first copy of the control.
            for name in ("repeat", "same_side", "cross_threshold"):
                with TemporaryDirectory(dir=temp) as folder:
                    stage = Path(folder)
                    variant = stage / "predictions.csv"
                    if name == "repeat":
                        shutil.copyfile(original, variant)
                    else:
                        perturb(original, variant, sample, name == "cross_threshold")
                    digest = _sha(variant)
                    if name == "repeat" and digest != original_hash:
                        raise ValueError("baseline identity changed")
                    trial = await replay(source, raw, variant, original, stage)
                    if (
                        tree_sha256(source) != code_hash
                        or _sha(variant) != digest
                        or _sha(original) != original_hash
                    ):
                        raise ValueError("input changed during diagnosis")
                    delta = compare_outputs(baseline, stage, score, trial)
                    report["runs"][name] = dict(delta, predictions_sha256=digest)
                    if name == "repeat" and (
                        delta["effect"] != "NO_OBSERVED_CHANGE"
                        or delta["trigger_changed"]
                        or delta["changed_tables"]
                        or delta["score_delta"]
                        or tree_sha256(baseline / "repaired") != tree_sha256(stage / "repaired")
                    ):
                        report["status"] = "UNSTABLE_CONTROL"
                        return report
        report["status"] = "COMPLETE"
    except (ValueError, RuntimeError, OSError, KeyError, csv.Error, TimeoutError) as exc:
        report["error_type"] = type(exc).__name__
    finally:
        report["seconds"] = round(time.monotonic() - start, 3)
    return report
