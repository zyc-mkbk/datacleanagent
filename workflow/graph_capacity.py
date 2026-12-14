"""Estimate scratch space for a frozen graph Test from archived aggregate counts."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil


def _positive_count(value, label):
    if type(value) is not int or value <= 0:
        raise ValueError(f"missing or invalid {label} in graph capacity metadata")
    return value


def check_test_capacity(*, test_raw: Path, output_dir: Path, frozen_snapshot: Path,
                        archive_report: Path | None = None) -> dict:
    """Fail before a one-shot attempt is reserved, without enumerating or reading Test raw."""
    raw = Path(test_raw).absolute()
    if raw.name != "raw" or raw.parent.name != "test" or raw.is_symlink() or raw.parent.is_symlink():
        raise ValueError("graph capacity check requires the dataset's test/raw path")
    dataset = raw.parent.parent.resolve()
    report = Path(archive_report) if archive_report else dataset / "v2_rawerror_k29_final_report.json"
    if report.is_symlink() or report.resolve().parent != dataset or not report.is_file():
        raise ValueError("missing trusted aggregate capacity report alongside the dataset splits")
    try:
        source = report.read_bytes()
        data = json.loads(source)
        if data["name"] != dataset.name:
            raise ValueError("capacity report names a different dataset")
        counts = data["splits"]["test"]
        cells = _positive_count(counts["total_cells"], "total_cells")
        rows = _positive_count(counts["total_rows"], "total_rows")
        model = json.loads((frozen_snapshot / "model/model_manifest.json").read_bytes())
        width = _positive_count(model["architecture"]["input_dim"], "embedding dimension")
    except (KeyError, TypeError) as exc:
        raise ValueError("incomplete archived size or frozen model metadata") from exc
    if rows > cells:
        raise ValueError("invalid archived test row/cell counts")
    # Every row has an fp16 embedding and every cell has two directed edges.
    # Use the shortest legal representation of each value in builder.py's cell
    # JSONL record (including its delimiters) to avoid assuming any raw text length.
    embeddings = rows * width * 2
    edges = cells * 2 * (2 * 8 + 2)
    shortest = {"column": "", "forward_edge_id": 0, "normalized_value": "", "observation_index": 0,
                "raw_value": "", "relation": "", "reverse_edge_id": 0, "row_id": 0, "row_number": 0,
                "shared_domain": "", "table": "", "value_node_id": 0}
    cell_json = cells * (len(json.dumps(shortest, ensure_ascii=True, sort_keys=True)) + 1)
    snapshot_copies = 2 * sum(p.stat().st_size for p in frozen_snapshot.rglob("*") if p.is_file())
    required = embeddings + edges + cell_json + snapshot_copies
    # This scenario assumes one distinct value per cell, with 1 KiB/cell for
    # variable-length JSONL/CSVs and scratch. It is an estimate, not a bound.
    planning = (rows + cells) * width * 2 + edges + cells * 1024 + snapshot_copies
    volume = Path(output_dir).resolve()
    while not volume.exists():
        volume = volume.parent
    free = shutil.disk_usage(volume).free
    if free < required:
        raise ValueError(f"图 Test 空间检查未通过：现有实现至少需 {required / 1024**3:.1f} GiB，"
                         f"目标卷可用 {free / 1024**3:.1f} GiB。")
    return {"source": str(report.resolve()), "source_sha256": hashlib.sha256(source).hexdigest(),
            "total_cells": cells, "total_rows": rows,
            "embedding_dimension": width, "minimum_required_bytes": required, "available_bytes": free,
            "row_embeddings_bytes": embeddings, "edges_bytes": edges, "minimum_cell_jsonl_bytes": cell_json,
            "snapshot_copies_bytes": snapshot_copies, "high_cardinality_planning_bytes": planning}
