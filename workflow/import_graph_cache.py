"""Host-side migration of the original adaptive runner's first-round K29 detections."""
from __future__ import annotations

import argparse
from dataclasses import replace
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

import numpy as np
import torch

from agent.graph_val_cli import load_config
from agent.graph_val_runner import RGCNBackend
from graph.builder import _read_rows, _safe_csv_files, _table_id
from graph.cell_runtime import _json, _sha256, load_model_bundle, prepare_target
from graph.embedding import _directory_artifact_identity
from workflow.graph_pseudo import _prediction_rows
from workflow.graph_replay import tree_sha256
from workflow.graph_target_cache import _FEATURES, _hashes

# This migration is specific to the reviewed, pre-cache detector implementation.
_LEGACY = "31de9881bdefd44e2532032f16e04dc6d063fb5ac7a294e9e2736631c92c4398"


def _raw_cells(root):
    for path in _safe_csv_files(root):
        table = _table_id(path, root)
        for row_number, columns, row in _read_rows(path):
            for column in columns:
                yield (table, row_number, column), row.get(column, "")


def _verify(config, raw, folder, report, bundle, model):
    """All source values, coordinates, decisions and digests; sample numeric inference."""
    predictions = folder / "predictions.csv"
    expected = dict(raw_sha256=tree_sha256(raw),
                    model_bundle_sha256=tree_sha256(config.model_bundle),
                    encoder_artifact_sha256=_directory_artifact_identity(config.embedding_model_dir)[0],
                    seed=config.seed, device=config.device, batch_size=config.batch_size)
    if (report["status"] != "SUCCESS" or report["labels_used"] is not False
            or report["detection_identity"] != expected
            or Path(report["predictions"]) != predictions or predictions.is_symlink()
            or _sha256(predictions) != report["predictions_sha256"]
            or report["model_sha256"] != config.expected_initial_model_sha256
            or report["model_sha256"] != _sha256(config.model_bundle / "weights.pt")
            or report["model_manifest_sha256"] != _sha256(config.model_bundle / "model_manifest.json")):
        raise ValueError("legacy detector identity does not match")
    digests = _hashes(folder, _FEATURES)
    graph = folder / "graph"
    manifest = _json(graph / "graph_manifest.json")
    count = report["observation_count"]
    if manifest["observation_count"] != count or count <= 0 or manifest["edge_count"] != count * 2:
        raise ValueError("incomplete legacy graph")
    for name in ("nodes", "edge_type", "edge_index"):
        if manifest["storage"][name] != ("nodes.jsonl" if name == "nodes" else name + ".npy"):
            raise ValueError("unexpected graph storage")
    values = np.load(folder / "value_embeddings.npy", mmap_mode="r", allow_pickle=False)
    if not all(np.isfinite(values[i:i+2048]).all() for i in range(0, len(values), 2048)):
        raise ValueError("invalid legacy embeddings")
    scores = np.empty(count, dtype=np.float64)
    with (graph / "cell_observations.jsonl").open(encoding="utf-8") as handle:
        for i, (source, line, prediction) in enumerate(zip(_raw_cells(raw), handle, _prediction_rows(predictions), strict=True)):
            key, value = source
            cell = json.loads(line)
            if (i >= count or key != prediction[0] or prediction[2] != bundle["threshold"]
                    or key != (cell["table"], cell["row_number"], cell["column"]) or value != cell["raw_value"]):
                raise ValueError("legacy graph or predictions misaligned")
            scores[i] = prediction[1]
    data = prepare_target(raw_dir=raw, bundle_root=config.model_bundle, bundle=bundle, output_dir=folder,
                          embedding_backend=None, device=config.device, seed=config.seed,
                          batch_size=config.batch_size, prepared_features=folder)
    batch = config.batch_size
    starts = np.unique(np.linspace(0, (count - 1) // batch, num=8, dtype=int)) * batch
    checked = 0
    model.eval()
    with torch.no_grad():
        for start in starts:
            indices = np.arange(start, min(start + batch, count))
            actual = torch.sigmoid(data.logits(model, indices)).cpu().numpy().astype(float)
            if (not np.allclose(actual, scores[indices], rtol=0, atol=1e-6)
                    or not np.array_equal(actual >= bundle["threshold"], scores[indices] >= bundle["threshold"])):
                raise ValueError("legacy prediction sample differs from replay")
            checked += len(indices)
    return digests, checked


def migrate(config, prior):
    if config.benchmark_profile != "k29-1p6" or not config.graph_cache_dir:
        raise ValueError("require explicit K29 profile and private cache")
    previous = load_config(prior / "config.json")
    if (previous.experiment_dir != prior / "val" or previous.train_raw != config.train_raw
            or previous.validation_raw != config.validation_raw or previous.model_bundle != config.model_bundle):
        raise ValueError("legacy run or raw input paths do not match")
    hashes = {path: sha for sha, path in (s.split(None, 1) for s in (prior / "CODE_SHA256SUMS").read_text().splitlines())}
    for name in ("builder", "features", "schema", "embedding", "cell_models", "cell_sampling", "cell_training_data", "cell_runtime"):
        path = "graph/" + name + ".py"
        expected = _LEGACY if name == "cell_runtime" else _sha256(Path(__file__).resolve().parents[1] / path)
        if hashes.get(path) != expected:
            raise ValueError("unaudited legacy graph implementation")
    bundle, model = load_model_bundle(config.model_bundle, device=config.device)
    summary = {}
    with TemporaryDirectory() as work:
        backend = RGCNBackend(replace(config, experiment_dir=Path(work) / "validation"))
        cache = backend.target_cache
        for split, raw, name in (("train", config.train_raw, "train_detection"),
                                 ("validation", config.validation_raw, "detection")):
            folder = prior / "val/host/rounds/round_0001" / name
            report = _json(folder / "detection_report.json")
            digests, sample = _verify(config, raw, folder, report, bundle, model)
            verified = (folder, digests, report["detection_identity"]["raw_sha256"])
            features, _ = cache.features(raw, config.model_bundle, split, imported=verified)
            if _hashes(features, _FEATURES) != digests:
                raise ValueError("imported features differ from the verified files")

            def copy_verified(*, output_dir, prepared_features, **kwargs):
                if prepared_features != features:
                    raise ValueError("unexpected features during import")
                output_dir.mkdir(parents=True)
                target = output_dir / "predictions.csv"
                shutil.copyfile(folder / "predictions.csv", target)
                if _sha256(target) != report["predictions_sha256"]:
                    raise ValueError("legacy predictions changed during import")
                return dict(status="SUCCESS", labels_used=False, predictions=str(target),
                            model_sha256=report["model_sha256"], model_manifest_sha256=report["model_manifest_sha256"],
                            observation_count=report["observation_count"])

            hit = backend.cache.detect(copy_verified, raw_dir=raw, model_bundle=config.model_bundle,
                                       output_dir=backend.cache.host / name, **backend.inference)
            if (hit["predictions_sha256"] != report["predictions_sha256"]
                    or hit["detection_identity"] != dict(report["detection_identity"], raw_root=str(raw))):
                raise ValueError("imported detector data mismatch")
            summary[split] = {k: hit[k] for k in ("predictions_sha256", "observation_count", "feature_key", "prediction_key")}
            summary[split]["replayed_cells"] = sample
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--prior-run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(migrate(load_config(args.config.resolve()), args.prior_run.resolve()), indent=2))
