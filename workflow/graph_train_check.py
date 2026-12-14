"""Train gating and worker-visible aggregate feedback used at every replay."""
from __future__ import annotations

from typing import Any


def train_replay_passed(report: dict[str, Any]) -> bool:
    """The manifest defines the files. Content quality never vetoes a submission."""
    files = report.get("file_reports") or []
    details = report.get("detail_metrics") or {}
    return bool(
        report.get("status") == "SUCCESS" and files and not report.get("extra_result_files")
        and details.get("reference_file_count") == details.get("matched_file_count") == len(files)
        and all(_shape_ok(row) for row in files)
    )


def _shape_ok(row):
    return (
        row.get("status") == "compared" and row.get("match_mode") == "relative_path"
        and not any(row.get(k) for k in ("missing_columns", "extra_columns", "missing_key_columns"))
        and bool(row.get("reference_columns")) and row.get("reference_columns") == row.get("result_columns")
    )


def train_feedback(report):
    """Never forward host paths, cell examples, unexpected names or raw exception text."""
    files = []
    for row in report["file_reports"]:
        n, m, paired = (int(row.get(k) or 0) for k in ("reference_rows", "result_rows", "matched_key_rows"))
        files.append({
            "file": row["relative_path"], "status": row["status"], "structure_ok": _shape_ok(row),
            "relative_path_ok": row.get("match_mode") == "relative_path",
            "missing_columns": row.get("missing_columns", []),
            "unexpected_column_count": len(row.get("extra_columns") or []),
            "column_order_ok": row.get("result_columns") == row.get("reference_columns"),
            "reference_rows": n, "result_rows": m, "matched_key_rows": paired,
            "unmatched_reference": n - paired, "unmatched_result": m - paired,
            "exact_rows": int(row.get("exact_row_matches") or 0), "score": row["metrics"]["file_score"],
        })
    return {"train_passed": train_replay_passed(report), "train_score": report["metrics"]["composite_score"],
            "extra_file_count": len(report.get("extra_result_files", [])), "files": files}
