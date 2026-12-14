"""Portable, label-free inference for the strict Cell R-GCN detector.

The bundle fixes the semantic table/relation vocabulary. New Row/Value IDs are
local graph indices, while learned table IDs always refer to the source schema.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn

from .builder import GraphBuildError, build_graph
from .schema import DEFAULT_SCHEMA, GraphSchema
from .cell_models import CellRGCN
from .cell_sampling import TargetMaskedNeighborSampler
from .cell_training_data import CellRecords, GraphCSR, NodeMetadata
from .embedding import EmbeddingBackend, EmbeddingOutOfMemoryError, Qwen3EmbeddingBackend


class CellRuntimeError(ValueError):
    pass


def _sha256(path: Path) -> str:
    value = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            value.update(chunk)
    return value.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise CellRuntimeError("manifest must be a JSON object")
    return value


def _write_json(path: Path, value: dict[str, Any]) -> None:
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _new_output(path: str | Path) -> Path:
    root = Path(path).expanduser().resolve()
    if root.exists() and (not root.is_dir() or any(root.iterdir())):
        raise CellRuntimeError("output directory must be new or empty")
    root.mkdir(parents=True, exist_ok=True)
    return root


def _isolated_output(output_dir: str | Path, *inputs: str | Path) -> Path:
    output = Path(output_dir).expanduser().resolve()
    for value in inputs:
        source = Path(value).expanduser().resolve()
        if output == source or source in output.parents or output in source.parents:
            raise CellRuntimeError("output directory must be outside and not overlap input assets")
    return output


def _embedding_identity(metadata: dict[str, Any]) -> dict[str, Any]:
    keys = ["type", "backend_implementation_version", "model_artifact_sha256", "tokenizer_sha256", "max_length", "pooling", "normalization"]
    if not metadata.get("model_artifact_sha256"):
        keys += ["model", "resolved_revision"]
    return {key: metadata[key] for key in keys if key in metadata}


def _backend_for(bundle: dict[str, Any], backend: EmbeddingBackend | None, device: str, embedding_model_dir: str | Path | None = None) -> EmbeddingBackend:
    expected = bundle["embedding_backend"]
    if backend is None:
        if expected.get("type") != "qwen3_transformers":
            raise CellRuntimeError("this embedding identity requires an explicitly supplied backend")
        local = Path(embedding_model_dir or expected.get("model", "")).expanduser()
        if not local.is_dir():
            raise CellRuntimeError("a local embedding snapshot is required; pass embedding_model_dir")
        backend = Qwen3EmbeddingBackend(str(local.resolve()), device=device, max_length=int(expected.get("max_length", 1024)))
    if backend.dimension != bundle["architecture"]["input_dim"] or _embedding_identity(backend.metadata) != _embedding_identity(expected):
        raise CellRuntimeError("embedding backend identity does not match frozen model bundle")
    return backend


def _model(architecture: dict[str, Any], device: torch.device) -> CellRGCN:
    return CellRGCN(
        architecture["input_dim"], architecture["hidden_dim"], architecture["relation_count"], architecture["table_count"],
        strict_rows=True, layer_count=architecture["rgcn_layers"], basis_count=architecture["rgcn_bases"], dropout=architecture["dropout"],
    ).to(device)


def _device(name: str) -> torch.device:
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    if name not in {"cpu", "cuda", "mps"}:
        raise CellRuntimeError("unsupported detector device")
    if name == "cuda" and not torch.cuda.is_available():
        raise CellRuntimeError("CUDA is unavailable")
    return torch.device(name)


def load_model_bundle(model_bundle: str | Path, *, device: str = "cpu") -> tuple[dict[str, Any], CellRGCN]:
    root = Path(model_bundle).expanduser().resolve()
    bundle = _json(root / "model_manifest.json")
    if bundle.get("schema_version") != 1 or bundle.get("model_type") != "strict_rgcn":
        raise CellRuntimeError("unsupported model bundle schema")
    relations = bundle.get("relations", {})
    if sorted(relations.values()) != list(range(len(relations))):
        raise CellRuntimeError("bundle relation IDs must be contiguous")
    if bundle["architecture"]["relation_count"] != len(relations) or bundle["architecture"]["table_count"] != len(bundle["tables"]):
        raise CellRuntimeError("bundle schema size mismatch")
    for name, expected in bundle["files"].items():
        if name not in {"weights.pt", "relation_embeddings.npy"} or _sha256(root / name) != expected:
            raise CellRuntimeError("model bundle integrity hash mismatch")
    if set(bundle["files"]) != {"weights.pt", "relation_embeddings.npy"}:
        raise CellRuntimeError("incomplete model bundle integrity manifest")
    threshold = float(bundle["threshold"])
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise CellRuntimeError("invalid frozen threshold")
    model = _model(bundle["architecture"], _device(device))
    model.load_state_dict(torch.load(root / "weights.pt", map_location=_device(device), weights_only=True))
    if any(not torch.isfinite(tensor).all() for tensor in model.state_dict().values()):
        raise CellRuntimeError("non-finite model parameters")
    relation_values = np.load(root / "relation_embeddings.npy", mmap_mode="r")
    if relation_values.shape != (len(relations), bundle["architecture"]["input_dim"]) or not np.isfinite(relation_values).all():
        raise CellRuntimeError("relation embedding shape or values do not match bundle")
    return bundle, model


def _save_bundle(output: Path, bundle: dict[str, Any], state: dict[str, torch.Tensor], relation_values: np.ndarray) -> dict[str, Any]:
    root = _new_output(output)
    torch.save({key: value.detach().cpu() for key, value in state.items()}, root / "weights.pt")
    np.save(root / "relation_embeddings.npy", np.asarray(relation_values, dtype=np.float16))
    bundle = {**bundle, "files": {name: _sha256(root / name) for name in ("weights.pt", "relation_embeddings.npy")}}
    _write_json(root / "model_manifest.json", bundle)
    return {"status": "SUCCESS", "model_bundle": str(root), "model_sha256": bundle["files"]["weights.pt"]}


def export_model_bundle(*, checkpoint: str | Path, graph_dir: str | Path, embedding_dir: str | Path, output_dir: str | Path) -> dict[str, Any]:
    checkpoint, graph_dir, embedding_dir = (Path(p).expanduser().resolve() for p in (checkpoint, graph_dir, embedding_dir))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    config = state["config"]
    if config.get("model_type") != "strict_rgcn" or int(config.get("rgcn_layers", 2)) != 2:
        raise CellRuntimeError("export requires the two-layer strict_rgcn model")
    graph_manifest = _json(graph_dir / "graph_manifest.json")
    embedding_manifest = _json(embedding_dir / "embedding_manifest.json")
    relations = _json(graph_dir / "relation_ids.json")
    if sorted(relations.values()) != list(range(len(relations))):
        raise CellRuntimeError("source relation IDs must be contiguous")
    if embedding_manifest["identity"].get("graph_manifest_sha256") != _sha256(graph_dir / "graph_manifest.json"):
        raise CellRuntimeError("source embedding graph identity mismatch")
    backend = embedding_manifest["identity"].get("backend")
    if not isinstance(backend, dict) or not backend.get("type"):
        raise CellRuntimeError("source embedding backend identity is required")
    relation_info = embedding_manifest["outputs"]["relation_embeddings"]
    relation_path = embedding_dir / relation_info["path"]
    if _sha256(relation_path) != relation_info["sha256"]:
        raise CellRuntimeError("source relation embedding hash mismatch")
    tables = sorted(graph_manifest["table_counts"])
    weights = state["model"]
    architecture = {
        "input_dim": int(weights["node_projection.weight"].shape[1]), "hidden_dim": int(config["hidden_dim"]),
        "relation_count": len(relations), "table_count": len(tables), "rgcn_layers": 2,
        "rgcn_bases": int(weights["layers.0.bases"].shape[0]), "dropout": float(config["dropout"]),
        "fanouts": list(config.get("fanouts", (16, 8))),
    }
    if architecture["input_dim"] != embedding_manifest["embedding_dimension"]:
        raise CellRuntimeError("source embedding dimension mismatch")
    _model(architecture, torch.device("cpu")).load_state_dict(weights)
    threshold = float(state.get("validation_threshold", float("nan")))
    if not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise CellRuntimeError("checkpoint must include a finite validation threshold")
    declared_identity = state.get("training_identity", {})
    source_hashes = {
        "graph_manifest_sha256": _sha256(graph_dir / "graph_manifest.json"),
        "relation_ids_sha256": _sha256(graph_dir / "relation_ids.json"),
        "relation_embeddings_sha256": _sha256(relation_path),
        "embedding_identity_sha256": embedding_manifest["identity"].get("identity_sha256"),
    }
    for name, expected in source_hashes.items():
        if name in declared_identity and declared_identity[name] != expected:
            raise CellRuntimeError("checkpoint source asset identity mismatch")
    bundle = {"schema_version": 1, "model_type": "strict_rgcn", "architecture": architecture, "threshold": threshold,
              "relations": relations, "tables": tables, "embedding_backend": backend,
              "graph_schema": graph_manifest.get("schema", DEFAULT_SCHEMA.to_dict()),
              "origin_checkpoint_sha256": _sha256(checkpoint), "generation": 0}
    return _save_bundle(_isolated_output(output_dir, graph_dir, embedding_dir, checkpoint), bundle, weights, np.load(relation_path, mmap_mode="r"))


@dataclass
class RuntimeGraph:
    records: CellRecords
    graph: GraphCSR
    metadata: NodeMetadata
    node_values: np.ndarray
    relation_values: np.ndarray
    coordinates: list[tuple[str, int, str]]
    seed: int
    fanouts: tuple[int, ...]

    def logits(self, model: CellRGCN, indices: np.ndarray, *, epoch: int = 0) -> torch.Tensor:
        sampled = TargetMaskedNeighborSampler(self.graph, self.metadata, fanouts=self.fanouts).sample(self.records, indices, seed=self.seed, epoch=epoch)
        device = next(model.parameters()).device
        values = np.zeros((len(sampled.node_id), self.node_values.shape[1]), dtype=np.float32)
        mask = sampled.node_type != 0
        values[mask] = self.node_values[sampled.node_id[mask]]
        def tensor(value):
            return torch.from_numpy(np.asarray(value)).to(device)
        return model(tensor(values), tensor(np.array(self.relation_values, dtype=np.float32)), tensor(sampled.node_type.astype(np.int64)), tensor(sampled.table_id.astype(np.int64)),
                     tensor(sampled.edge_source), tensor(sampled.edge_target), tensor(sampled.edge_relation), tensor(sampled.edge_hop),
                     tensor(sampled.target_row), tensor(sampled.target_value), tensor(sampled.target_relation))


def _graph_view(graph_dir: Path, bundle_root: Path, bundle: dict[str, Any], node_values: np.ndarray, records: CellRecords, *, seed: int, coordinates=None) -> RuntimeGraph:
    manifest = _json(graph_dir / "graph_manifest.json")
    relations = _json(graph_dir / "relation_ids.json")
    if any(name not in bundle["relations"] for name in relations):
        raise CellRuntimeError("source graph schema contains unknown relation")
    relation_map = np.asarray([bundle["relations"][name] for name, _ in sorted(relations.items(), key=lambda pair: pair[1])], dtype=np.int64)
    edge_index = np.load(graph_dir / manifest["storage"]["edge_index"], mmap_mode="r")
    edge_type = np.load(graph_dir / manifest["storage"]["edge_type"], mmap_mode="r")
    node_count = int(manifest["node_count"])
    sources, targets = edge_index
    order = np.argsort(targets, kind="stable")
    offsets = np.zeros(node_count + 1, dtype=np.int64)
    offsets[1:] = np.cumsum(np.bincount(targets, minlength=node_count))
    positions = np.empty(len(order), dtype=np.int64)
    positions[order] = np.arange(len(order))
    graph = GraphCSR(offsets, np.asarray(sources[order]), relation_map[np.asarray(edge_type[order], dtype=np.int64)], np.asarray(order), positions)
    node_types = np.ones(node_count, dtype=np.uint8)
    table_ids = np.full(node_count, -1, dtype=np.int16)
    table_map = {name: index for index, name in enumerate(bundle["tables"])}
    with (graph_dir / manifest["storage"]["nodes"]).open(encoding="utf-8") as handle:
        for line in handle:
            node = json.loads(line)
            if node["node_type"] == "Row":
                if node["table"] not in table_map:
                    raise CellRuntimeError("source graph schema contains unknown table")
                node_types[node["node_id"]] = 0
                table_ids[node["node_id"]] = table_map[node["table"]]
    records = CellRecords(**{name: relation_map[value] if name == "relation_id" else value for name, value in records.__dict__.items()})
    return RuntimeGraph(records, graph, NodeMetadata(node_types, table_ids, tuple(bundle["tables"])), node_values,
                        np.load(bundle_root / "relation_embeddings.npy", mmap_mode="r"), coordinates or [], seed, tuple(bundle["architecture"]["fanouts"]))


def _encode_target_values(nodes: Path, values: np.memmap, backend: EmbeddingBackend, batch_size: int) -> None:
    """Encode non-row nodes in input order, retaining the smaller batch size after an OOM."""
    effective_batch = batch_size
    pending_ids, pending_texts = [], []

    def flush():
        nonlocal effective_batch
        while pending_ids:
            size = min(effective_batch, len(pending_ids))
            try:
                encoded = np.asarray(backend.encode(pending_texts[:size]).values, dtype=np.float32)
            except EmbeddingOutOfMemoryError as exc:
                if size == 1:
                    raise CellRuntimeError("target embedding ran out of device memory at batch size 1") from exc
                effective_batch = max(1, size // 2)
                print(f"Target embedding OOM at batch size {size}; retrying with {effective_batch}.",
                      file=sys.stderr, flush=True)
                continue
            if encoded.shape != (size, values.shape[1]) or not np.isfinite(encoded).all():
                raise CellRuntimeError("embedding backend produced invalid values")
            if not np.allclose(np.linalg.norm(encoded, axis=1), 1.0, atol=2e-3):
                raise CellRuntimeError("embedding values must be L2 normalized")
            values[pending_ids[:size]] = encoded
            del pending_ids[:size]
            del pending_texts[:size]

    with nodes.open(encoding="utf-8") as handle:
        for line in handle:
            node = json.loads(line)
            if node["node_type"] != "Row":
                pending_ids.append(node["node_id"])
                pending_texts.append(node["embedding_text"])
                if len(pending_ids) >= effective_batch:
                    flush()
    flush()
    values.flush()


def build_target_features(*, raw_dir: Path, bundle: dict[str, Any], output_dir: Path,
                          embedding_backend: EmbeddingBackend | None, device: str, batch_size: int,
                          embedding_model_dir: Path | None) -> None:
    backend = _backend_for(bundle, embedding_backend, device, embedding_model_dir)
    graph_dir = output_dir / "graph"
    try:
        manifest = build_graph(raw_dir, graph_dir, schema=GraphSchema.from_dict(bundle["graph_schema"]), split="validation", relation_ids=bundle["relations"])
    except GraphBuildError as exc:
        raise CellRuntimeError(str(exc)) from exc
    dimension = bundle["architecture"]["input_dim"]
    values = np.lib.format.open_memmap(output_dir / "value_embeddings.npy", mode="w+", dtype=np.float16, shape=(manifest["node_count"], dimension))
    values[:] = 0
    _encode_target_values(graph_dir / "nodes.jsonl", values, backend, batch_size)


def prepare_target(*, raw_dir: Path, bundle_root: Path, bundle: dict[str, Any], output_dir: Path, embedding_backend: EmbeddingBackend | None, device: str, seed: int, batch_size: int, embedding_model_dir: str | Path | None = None, prepared_features: Path | None = None) -> RuntimeGraph:
    if batch_size < 1 or seed < 0:
        raise CellRuntimeError("batch_size must be positive and seed nonnegative")
    features = prepared_features or output_dir
    if prepared_features is None:
        build_target_features(raw_dir=raw_dir, bundle=bundle, output_dir=output_dir,
                              embedding_backend=embedding_backend, device=device, batch_size=batch_size,
                              embedding_model_dir=embedding_model_dir)
    graph_dir = features / "graph"
    manifest = _json(graph_dir / "graph_manifest.json")
    values = np.load(features / "value_embeddings.npy", mmap_mode="r", allow_pickle=False)
    if (values.dtype != np.float16 or values.shape != (manifest["node_count"], bundle["architecture"]["input_dim"])
            or manifest["schema"] != bundle["graph_schema"]
            or _json(graph_dir / "relation_ids.json") != bundle["relations"]):
        raise CellRuntimeError("target feature format or schema mismatch")
    count = manifest["observation_count"]
    arrays = {name: np.zeros(count, dtype=np.int64) for name in CellRecords.__dataclass_fields__}
    arrays["fold"].fill(-1)
    arrays["source"].fill(-1)
    coords = []
    with (graph_dir / "cell_observations.jsonl").open(encoding="utf-8") as handle:
        for index, line in enumerate(handle):
            cell = json.loads(line)
            if index >= count or cell["observation_index"] != index:
                raise CellRuntimeError("target graph coordinate order mismatch")
            for field in ["observation_index", "row_id", "value_node_id", "forward_edge_id", "reverse_edge_id"]:
                arrays[field][index] = cell[field]
            arrays["relation_id"][index] = bundle["relations"][cell["relation"]]
            coords.append((cell["table"], int(cell["row_number"]), cell["column"]))
    if len(coords) != count:
        raise CellRuntimeError("incomplete target graph")
    return _graph_view(graph_dir, bundle_root, bundle, values, CellRecords(**arrays), seed=seed, coordinates=coords)


def run_detection(*, raw_dir: str | Path, model_bundle: str | Path, output_dir: str | Path, embedding_backend: EmbeddingBackend | None = None, device: str = "cpu", seed: int = 666, batch_size: int = 64, embedding_model_dir: str | Path | None = None, prepared_features: Path | None = None) -> dict[str, Any]:
    bundle_root = Path(model_bundle).expanduser().resolve()
    bundle, model = load_model_bundle(bundle_root, device=device)
    raw = Path(raw_dir).expanduser().resolve()
    output = _new_output(_isolated_output(output_dir, raw, bundle_root, *((embedding_model_dir,) if embedding_model_dir else ())))
    data = prepare_target(raw_dir=raw, bundle_root=bundle_root, bundle=bundle, output_dir=output, embedding_backend=embedding_backend, device=device, seed=seed, batch_size=batch_size, embedding_model_dir=embedding_model_dir, prepared_features=prepared_features)
    model.eval()
    count = 0
    with (output / "predictions.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["table", "raw_row_index", "column", "dirty_score", "threshold", "prediction"])
        writer.writeheader()
        with torch.no_grad():
            for start in range(0, len(data.records), batch_size):
                indices = np.arange(start, min(start + batch_size, len(data.records)))
                scores = torch.sigmoid(data.logits(model, indices)).cpu().numpy()
                if not np.isfinite(scores).all():
                    raise CellRuntimeError("inference produced non-finite probabilities")
                for index, score in zip(indices, scores):
                    table, row, column = data.coordinates[int(index)]
                    writer.writerow({"table": table, "raw_row_index": row, "column": column, "dirty_score": float(score), "threshold": bundle["threshold"], "prediction": int(float(score) >= bundle["threshold"])})
                    count += 1
    report = {"status": "SUCCESS", "predictions": str(output / "predictions.csv"), "model_sha256": bundle["files"]["weights.pt"], "model_manifest_sha256": _sha256(bundle_root / "model_manifest.json"), "observation_count": count, "labels_used": False}
    _write_json(output / "detection_report.json", report)
    return report
