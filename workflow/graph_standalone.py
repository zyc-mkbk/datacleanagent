"""One offline, label-free Val check of the selected scripts before freezing."""
from __future__ import annotations

import csv
import hashlib
import time
from pathlib import Path
from tempfile import TemporaryDirectory

from workflow.graph_pseudo import _paired_rows
from workflow.graph_replay import execute_stage, load_graph_submission, snapshot_code, tree_sha256


def standalone_argv(argv: tuple[str, ...]) -> tuple[str, ...]:
    """Keep the very same executable, script and arguments, omitting graph input."""
    result = []
    for token in argv:
        if token == "{predictions}":
            if result and result[-1] == "--predictions":
                result.pop()
        elif token == "--predictions={predictions}":
            continue
        elif "{predictions}" in token:
            raise ValueError("unsupported graph argument")
        else:
            result.append(token)
    if "--predictions" in result:
        raise ValueError("unexpected predictions switch")
    return tuple(result)


def _compare_tables(baseline: Path, trial: Path) -> dict:
    """Compare only with the selected replay. Never open references or cell logs."""
    def tables(root):
        return {p.relative_to(root): p for p in root.rglob("*.csv") if p.is_file()}

    expected, actual = tables(baseline), tables(trial)
    if not expected or expected.keys() != actual.keys():
        raise ValueError("different table set")
    changed = []
    for name, original in sorted(expected.items()):
        with original.open("rb") as left, actual[name].open("rb") as right:
            if hashlib.file_digest(left, "sha256").digest() == hashlib.file_digest(right, "sha256").digest():
                continue
        with original.open(encoding="utf-8-sig", newline="") as left, actual[name].open(
                encoding="utf-8-sig", newline="") as right:
            header = next(csv.reader(left, strict=True), None)
            reader = csv.reader(right, strict=True)
            if not header or next(reader, None) != header or any(len(row) != len(header) for row in reader):
                raise ValueError("invalid standalone table structure")
        changed.append(name.as_posix())
    return {"total": len(expected), "identical": len(expected) - len(changed), "changed": changed}


async def check_standalone(*, code: Path, code_hash: str, raw: Path, raw_hash: str,
                           baseline: Path, timeout: float) -> dict:
    """No predictions, detector, worker, scorer, or additional submission."""
    started = time.monotonic()
    report = {"status": "FAILED", "stage": "prepare", "code_sha256": code_hash, "raw_sha256": raw_hash}
    try:
        with TemporaryDirectory(dir=baseline.parent, prefix="standalone-") as tmp:
            root = Path(tmp)
            source = root / "pipeline"
            if snapshot_code(code, source) != code_hash or tree_sha256(raw) != raw_hash:
                raise ValueError("standalone input identity changed")
            submission = load_graph_submission(source)
            repair = standalone_argv(submission.repair_argv)
            convert = standalone_argv(submission.convert_argv)
            repaired, result = root / "repaired", root / "result"
            report["stage"] = "repair"
            await execute_stage(workdir=source, argv=repair, raw_root=raw, predictions=None,
                                output_dir=repaired, runtime_dir=root / "repair_runtime",
                                review_path=root / "agent_reviews.csv", timeout_seconds=timeout)
            report["stage"] = "repaired_tables"
            report["repaired"] = _compare_tables(baseline / "repaired", repaired)
            if report["repaired"]["changed"]:
                for _ in _paired_rows(raw, repaired):
                    pass
            report["stage"] = "convert"
            await execute_stage(workdir=source, argv=convert, raw_root=repaired, predictions=None,
                                output_dir=result, runtime_dir=root / "convert_runtime", timeout_seconds=timeout)
            report["stage"] = "target_tables"
            report["result"] = _compare_tables(baseline / "result", result)
            if tree_sha256(source) != code_hash or tree_sha256(raw) != raw_hash:
                raise ValueError("standalone inputs changed during replay")
            report.update(status="PASS", stage="complete", repair_argv=repair, convert_argv=convert,
                          identical=not (report["repaired"]["changed"] or report["result"]["changed"]))
    except (ValueError, RuntimeError, OSError, KeyError, csv.Error, IndexError) as exc:
        report.update(status="FAILED", error_type=type(exc).__name__)
    report["seconds"] = round(time.monotonic() - started, 3)
    return report
