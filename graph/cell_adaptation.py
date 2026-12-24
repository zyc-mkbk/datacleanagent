"""Val adaptation with source supervised replay and Agent-reviewed raw/repaired cells."""
from __future__ import annotations

from contextlib import nullcontext
import time
import csv
import json
import math
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import torch
from torch import nn

from .cell_training_data import PreparedCellTrainingData, prepare_cell_training_data, prepare_graph_cache
from .cell_runtime import (
    CellRuntimeError, RuntimeGraph, _embedding_identity, _graph_view, _isolated_output, _new_output,
    _save_bundle, _sha256, _write_json, load_model_bundle, prepare_target,
)
from .embedding import EmbeddingBackend


class ReviewedCell(NamedTuple):
    coordinate: tuple[str, int, str]
    view: str
    label: int


def _source_view(source: PreparedCellTrainingData, root: Path, bundle: dict, seed: int) -> RuntimeGraph:
    """Reuse source CSR across rounds when its native vocabulary matches the bundle."""
    nodes = np.load(source.node_embeddings_path, mmap_mode="r")
    relation_ids = json.loads((source.graph_dir / "relation_ids.json").read_text(encoding="utf-8"))
    tables = sorted(source.graph_manifest["table_counts"])
    if relation_ids != bundle["relations"] or tables != bundle["tables"]:
        # Subset/reordered vocabularies need the existing relation and table remapping.
        return _graph_view(source.graph_dir, root, bundle, nodes, source.records, seed=seed)
    graph, metadata = prepare_graph_cache(source)
    return RuntimeGraph(source.records, graph, metadata, nodes, np.load(root / "relation_embeddings.npy", mmap_mode="r"),
                        [], seed, tuple(bundle["architecture"]["fanouts"]))


def _read_pseudo_cells(path: Path) -> list[ReviewedCell]:
    cells = []
    labels_by_coordinate = {}
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        fields = reader.fieldnames or []
        if len(set(fields)) != len(fields) or not {"table", "raw_row_index", "column", "label"}.issubset(fields):
            raise CellRuntimeError("pseudo Cells require unique fields including table, raw_row_index, column and label")
        for row in reader:
            # The legacy schema contains only post-repair negative examples.
            view = row.get("view", "repaired")
            try:
                coordinate = (row["table"], int(row["raw_row_index"]), row["column"])
                label = row["label"]
                if (None in row or coordinate[1] < 1 or not coordinate[0] or not coordinate[2]
                        or view not in ("raw", "repaired") or label not in ("0", "1")
                        or (view == "repaired" and label != "0")):
                    raise ValueError()
                known = labels_by_coordinate.setdefault(coordinate, {})
                known_clean_raw = known.get("raw") == 0 or (view == "raw" and label == "0")
                has_repair = "repaired" in known or view == "repaired"
                if view in known or (has_repair and known_clean_raw):
                    raise ValueError()
                known[view] = int(label)
                cells.append(ReviewedCell(coordinate, view, int(label)))
            except (TypeError, ValueError) as exc:
                raise CellRuntimeError("invalid, duplicate or conflicting pseudo Cell") from exc
    return cells


def _verify_views(views, raw, repaired, pseudo):
    """Bind the active evidence to the exact data the optimizer will read."""
    from workflow.graph_replay import tree_sha256
    if (not raw or tree_sha256(Path(raw)) != views["raw"]
            or _sha256(Path(pseudo)) != views["pseudo"]
            or (views["repaired"] is not None and tree_sha256(Path(repaired)) != views["repaired"])):
        raise CellRuntimeError("adaptation inputs differ from the verified evidence")


def run_adaptation(
    *, parent_bundle: str | Path, source_graph_dir: str | Path,
    source_supervision_dir: str | Path, source_embedding_dir: str | Path,
    target_raw_dir: str | Path, pseudo_cells: str | Path, output_dir: str | Path,
    original_raw_dir: str | Path | None = None,
    expected_views: dict[str, str | None] | None = None,
    target_cache: Any = None,
    embedding_backend: EmbeddingBackend | None = None, device: str = "cpu", epochs: int = 2,
    learning_rate: float = 3e-5, batch_size: int = 64, pseudo_weight: float = 0.25, seed: int = 666, embedding_model_dir: str | Path | None = None,
    _training_cpus: tuple[int, ...] = (), _feature_seconds: float = 0.0,
) -> dict[str, Any]:
    if epochs < 1 or batch_size < 1 or seed < 0 or not math.isfinite(learning_rate) or learning_rate <= 0 or not math.isfinite(pseudo_weight) or pseudo_weight <= 0:
        raise CellRuntimeError("invalid adaptation optimizer configuration")
    root = Path(parent_bundle).expanduser().resolve()
    if _training_cpus and (device != "cuda" or not expected_views or target_cache is None):
        raise CellRuntimeError("parallel training requires verified cached inputs")
    bundle, model = load_model_bundle(root, device="cpu" if _training_cpus else device)
    if expected_views is not None:
        _verify_views(expected_views, original_raw_dir, target_raw_dir, pseudo_cells)
    cells = _read_pseudo_cells(Path(pseudo_cells))
    view_names = np.asarray([cell.view for cell in cells], dtype="U8")
    target_labels = np.asarray([cell.label for cell in cells], dtype=np.float32)
    raw_mask = view_names == "raw"
    counts = {"raw_error": int(np.count_nonzero(raw_mask & (target_labels == 1))),
              "raw_clean": int(np.count_nonzero(raw_mask & (target_labels == 0))),
              "repaired_clean": int(np.count_nonzero(view_names == "repaired"))}
    if expected_views is not None and bool(counts["repaired_clean"]) != bool(expected_views["repaired"]):
        raise CellRuntimeError("active labels do not match the verified repair view")
    if not cells:
        return {"status": "SKIPPED_NO_PSEUDO", "model_bundle": str(root), "model_sha256": bundle["files"]["weights.pt"], "pseudo_count": 0, "pseudo_label_counts": counts}
    if raw_mask.any() and original_raw_dir is None:
        raise CellRuntimeError("raw pseudo Cells require original_raw_dir")
    if (raw_mask.any() and counts["repaired_clean"] and
            Path(original_raw_dir).resolve() == Path(target_raw_dir).resolve()):
        raise CellRuntimeError("raw and repaired pseudo Cells require distinct input views")
    inputs = [root, target_raw_dir, pseudo_cells, source_graph_dir, source_supervision_dir, source_embedding_dir]
    inputs.extend(path for path in (original_raw_dir, embedding_model_dir) if path is not None)
    output = _new_output(_isolated_output(output_dir, *inputs))
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    source = prepare_cell_training_data(source_graph_dir, source_supervision_dir, source_embedding_dir)
    actual_backend = source.embedding_manifest["identity"].get("backend", {})
    if source.identity.embedding_dimension != bundle["architecture"]["input_dim"] or _embedding_identity(actual_backend) != _embedding_identity(bundle["embedding_backend"]):
        raise CellRuntimeError("source replay embedding identity does not match bundle")
    source_indices = source.records.indices_for_folds((0, 1, 2))
    source_labels = source.records.label[source_indices]
    if set(source_labels.tolist()) != {0, 1}:
        raise CellRuntimeError("source replay requires both clean and dirty training labels")
    source_view = _source_view(source, root, bundle, seed)
    targets = {}
    target_indices = np.empty(len(cells), dtype=np.int64)
    for view, path in (("raw", original_raw_dir), ("repaired", target_raw_dir)):
        positions = np.flatnonzero(view_names == view)
        if not len(positions):
            continue
        # Keep the legacy post-repair graph and embedding locations in the output.
        feature_dir = output if view == "repaired" else output / "raw"
        feature_dir.mkdir(exist_ok=True)
        prepared = None
        if target_cache is not None:
            prepared, hit = target_cache.features(Path(path), root, "validation" if view == "raw" else "repaired")
            _write_json(feature_dir / "feature_source.json", {"feature_key": prepared.name, "cache_hit": hit})
        target = prepare_target(raw_dir=Path(path).expanduser().resolve(), bundle_root=root, bundle=bundle,
                                output_dir=feature_dir, embedding_backend=embedding_backend, device=device,
                                seed=seed, batch_size=batch_size, embedding_model_dir=embedding_model_dir,
                                prepared_features=prepared)
        requested = {cells[i].coordinate for i in positions}
        lookup = {coordinate: index for index, coordinate in enumerate(target.coordinates) if coordinate in requested}
        try:
            target_indices[positions] = [lookup[cells[i].coordinate] for i in positions]
        except KeyError as exc:
            raise CellRuntimeError(f"pseudo Cell missing from {view} target graph") from exc
        # Subsequent sampling uses numeric record indices. Release all observed
        # coordinate strings before building a second (raw/repaired) view.
        target.coordinates.clear()
        targets[view] = target
    if _training_cpus:
        from .ordered_training import OrderedTraining
        context = OrderedTraining([source_view, *targets.values()], _training_cpus, batch_size)
    else:
        context = nullcontext()

    def epoch_plan(epoch):
        permutation = rng.permutation(len(cells))
        for start in range(0, len(permutation), batch_size):
            target_batch = permutation[start:start + batch_size]
            source_batch = rng.choice(source_indices, size=min(batch_size, len(source_indices)), replace=False)
            positions = tuple(target_batch[view_names[target_batch] == view] for view in targets)
            yield epoch, (source_batch, *(target_indices[p] for p in positions)), positions

    timing = {}
    with context as pool:
        if pool is not None:
            model = model.to(device)
        before = {name: value.detach().clone() for name, value in model.state_dict().items()}
        # Embedding backends may initialize their own modules; keep their RNG use
        # outside the deterministic detector optimization sequence.
        torch.manual_seed(seed)
        optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=1e-4)
        positive_weight = float((source_labels == 0).sum()) / float((source_labels == 1).sum())
        criterion = nn.BCEWithLogitsLoss(pos_weight=torch.tensor(positive_weight, device=next(model.parameters()).device))
        losses = []
        steps = 0
        started = time.monotonic()
        for epoch in range(epochs):
            model.train()
            epoch_losses = []
            stream = epoch_plan(epoch)
            batches = pool.batches(stream) if pool is not None else ((item, None) for item in stream)
            for (_, indices, subsets), parts in batches:
                source_batch = indices[0]
                optimizer.zero_grad(set_to_none=True)
                source_logits = (source_view.logits(model, source_batch, epoch=epoch) if pool is None
                                 else pool.logits(model, parts, 0))
                labels = torch.as_tensor(source.records.label[source_batch], dtype=torch.float32, device=source_logits.device)
                source_loss = criterion(source_logits, labels)
                batch_logits, batch_labels = [], []
                for index, target in enumerate(targets.values(), 1):
                    positions = subsets[index-1]
                    if len(positions):
                        logits = (target.logits(model, indices[index], epoch=epoch) if pool is None
                                  else pool.logits(model, parts, index))
                        batch_logits.append(logits)
                        batch_labels.append(torch.as_tensor(target_labels[positions], device=logits.device))
                # A raw or repaired example has the same weight, even when their counts differ.
                target_loss = nn.functional.binary_cross_entropy_with_logits(torch.cat(batch_logits), torch.cat(batch_labels))
                loss = source_loss + pseudo_weight * target_loss
                if not torch.isfinite(loss):
                    raise CellRuntimeError("adaptation produced a non-finite loss; parent bundle retained")
                loss.backward()
                if any(parameter.grad is not None and not torch.isfinite(parameter.grad).all() for parameter in model.parameters()):
                    raise CellRuntimeError("adaptation produced non-finite gradients; parent bundle retained")
                optimizer.step()
                epoch_losses.append(float(loss.detach().cpu()))
                steps += 1
            losses.append(float(np.mean(epoch_losses)))
        if steps != epochs * math.ceil(len(cells) / batch_size):
            raise CellRuntimeError("incomplete optimizer pass")
        if pool is not None:
            timing = dict(sampling_workers=pool.workers, ordered_steps=True, prefetch_slots=2*pool.workers,
                          feature_seconds=_feature_seconds, optimizer_seconds=round(time.monotonic()-started, 3),
                          shared_bytes=pool.shared_bytes, cuda_peak_allocated=torch.cuda.max_memory_allocated(),
                          cuda_peak_reserved=torch.cuda.max_memory_reserved())
    if any(not torch.isfinite(value).all() for value in model.state_dict().values()):
        raise CellRuntimeError("adaptation produced non-finite weights; parent bundle retained")
    if all(torch.equal(value, before[name]) for name, value in model.state_dict().items()):
        raise CellRuntimeError("adaptation completed without changing weights")
    child_bundle = {**bundle, "generation": int(bundle.get("generation", 0)) + 1,
                    "parent_model_sha256": bundle["files"]["weights.pt"], "parent_manifest_sha256": _sha256(root / "model_manifest.json")}
    exported = _save_bundle(output / "model_bundle", child_bundle, model.state_dict(), np.load(root / "relation_embeddings.npy", mmap_mode="r"))
    report = {**exported, "source_training_folds": [0, 1, 2], "source_training_count": int(len(source_indices)),
              "source_positive_count": int((source_labels == 1).sum()), "source_negative_count": int((source_labels == 0).sum()),
              "verified_views": expected_views, "pseudo_count": len(cells), "pseudo_label_counts": counts,
              "source_replay_neighborhood": "provided_source_graph", "optimizer_reinitialized": True, "losses": losses,
              "optimizer_steps": steps, "learning_rate": learning_rate, "pseudo_weight": pseudo_weight,
              "parent_model_sha256": bundle["files"]["weights.pt"], "threshold": bundle["threshold"],
              "private_validation_labels_used": False, "source_replay_identity": source.identity.to_dict()}
    report.update(timing)
    _write_json(output / "adaptation_report.json", report)
    return report
