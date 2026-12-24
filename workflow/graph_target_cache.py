"""Host-only, content-addressed Train/Val features and exact detector outputs.

An experiment owns its predictions copy. Neither the Worker nor frozen Test
mounts the cache. A published directory is immutable and always verified.
"""
from __future__ import annotations

from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from agent.harness_sandbox import require_path_isolated
from graph.cell_runtime import _embedding_identity, _json, _sha256, _write_json, build_target_features
from graph.embedding import _directory_artifact_identity
from workflow.graph_replay import tree_sha256


_GRAPH_FILES = ("graph_manifest.json", "nodes.jsonl", "cell_observations.jsonl", "edge_index.npy",
                "edge_type.npy", "relation_ids.json", "relation_texts.jsonl")
_FEATURES = ("value_embeddings.npy", *("graph/" + name for name in _GRAPH_FILES))


def _digest(data):
    return hashlib.sha256(json.dumps(data, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _code_digest(names):
    root = Path(__file__).resolve().parents[1] / "graph"
    return _digest({name: _sha256(root / (name + ".py")) for name in names})


def _hashes(folder, names):
    hashes = {}
    for name in names:
        path = folder / name
        if not path.is_file() or path.resolve() != path:
            raise ValueError("missing or linked graph cache file")
        hashes[name] = _sha256(path)
    return hashes


def _private(folder):
    if folder.resolve() != folder:
        raise ValueError("linked cache directory")
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    info = folder.stat()
    if info.st_uid != os.getuid() or info.st_mode & 0o077:
        raise ValueError("graph cache must be private to the current user")


@contextmanager
def _entry(parent, key, identity, names):
    """Only rename a complete, checked entry into place under a per-key lock."""
    _private(parent)
    directory = parent / key
    fd = os.open(parent / (key + ".lock"), os.O_CREAT | os.O_RDWR | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, "r+") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if directory.is_symlink():
            raise ValueError("linked graph cache entry")
        if directory.exists():
            meta = directory / "cache_manifest.json"
            if meta.is_symlink() or not meta.is_file():
                raise ValueError("missing graph cache manifest")
            stored = _json(meta)
            if stored.get("identity") != identity or stored.get("files") != _hashes(directory, names):
                raise ValueError("graph cache identity or checksum mismatch")
            yield directory, True
        else:
            with TemporaryDirectory(dir=parent, prefix=".building-") as temporary:
                stage = Path(temporary) / "data"
                stage.mkdir(mode=0o700)
                yield stage, False
                _write_json(stage / "cache_manifest.json", {"identity": identity, "files": _hashes(stage, names)})
                stage.rename(directory)


class TargetCache:
    def __init__(self, config):
        self.config = config
        self.root = Path(config.graph_cache_dir).absolute()
        self.splits = {"train": config.train_raw.resolve(), "validation": config.validation_raw.resolve()}
        self.experiment = config.experiment_dir.resolve()
        require_path_isolated(self.root, [*self.splits.values(), self.experiment, config.validation_gold,
                              config.train_reference, config.model_bundle, config.embedding_model_dir,
                              config.source_supervision_dir, config.source_graph_dir, config.source_embedding_dir],
                              error_message="shared graph cache overlaps experiment inputs or outputs")
        self.feature_code = _code_digest(("builder", "schema", "features", "embedding", "cell_runtime"))
        modules = ("cell_models", "cell_sampling", "cell_training_data", "cell_runtime")
        if getattr(config, "inference_workers", 0):
            modules += ("parallel_detection",)
        self.detector_code = _code_digest(modules)

    def features(self, raw, model, split, *, encoder_hash=None, imported=None):
        c = self.config
        raw = Path(raw).resolve(strict=True)
        if split == "repaired":
            if not raw.is_relative_to(self.experiment / "host") or imported is not None:
                raise ValueError("repair cache requires a verified private view")
        elif self.splits.get(split) != raw:
            raise ValueError("wrong raw split for graph cache")
        _private(self.root)
        if encoder_hash is None:
            encoder_hash = _directory_artifact_identity(c.embedding_model_dir)[0]
        bundle = _json(Path(model) / "model_manifest.json")
        encoding = _embedding_identity(bundle["embedding_backend"])
        if encoding.get("model_artifact_sha256") != encoder_hash:
            raise ValueError("graph cache encoder is incompatible with this detector")
        identity = {"format": 1, "split": split, "raw_sha256": tree_sha256(raw), "encoder": encoding,
                    "width": bundle["architecture"]["input_dim"], "feature_code": self.feature_code,
                    "schema": _digest({k: bundle[k] for k in ("graph_schema", "relations", "tables")}),
                    "device": c.device, "encoder_batch_size": c.batch_size}
        key = _digest(identity)
        folder = self.root / split / "features"
        with _entry(folder, key, identity, _FEATURES) as (stage, hit):
            if not hit:
                if imported is None:
                    build_target_features(raw_dir=raw, bundle=bundle, output_dir=stage, embedding_backend=None,
                                          device=c.device, batch_size=c.batch_size, embedding_model_dir=c.embedding_model_dir)
                else:
                    source, expected_files, expected_raw = imported
                    if identity["raw_sha256"] != expected_raw:
                        raise ValueError("legacy graph input changed during migration")
                    (stage / "graph").mkdir()
                    for name in _FEATURES:
                        shutil.copyfile(source / name, stage / name)
                    if _hashes(stage, _FEATURES) != expected_files:
                        raise ValueError("legacy features changed during migration")
                if tree_sha256(raw) != identity["raw_sha256"]:
                    raise ValueError("input changed during feature preparation")
        return folder / key, hit

    def detect(self, run_detection, identity, kwargs):
        raw, model = Path(kwargs["raw_dir"]).resolve(), Path(kwargs["model_bundle"]).resolve()
        split = next((k for k, path in self.splits.items() if path == raw), None)
        if split is None:
            raise ValueError("only configured Train/Val raw inputs may use the shared detector")
        features, reused = self.features(raw, model, split, encoder_hash=identity["encoder_artifact_sha256"])
        if _json(features / "cache_manifest.json")["identity"]["raw_sha256"] != identity["raw_sha256"]:
            raise ValueError("input changed during detector setup")
        pred_key = {k: identity[k] for k in ("raw_sha256", "model_bundle_sha256", "device", "seed", "batch_size")}
        pred_key.update(features=features.name, detector_code=self.detector_code)
        output = Path(kwargs["output_dir"])
        key = _digest(pred_key)
        folder = self.root / split / "predictions"
        with _entry(folder, key, pred_key, ("predictions.csv", "result.json")) as (stage, hit):
            if not hit:
                result = run_detection(**kwargs, prepared_features=features)
                path = Path(result["predictions"])
                if (path != output / "predictions.csv" or path.is_symlink() or result["status"] != "SUCCESS"
                        or result["labels_used"] is not False or tree_sha256(raw) != identity["raw_sha256"]
                        or tree_sha256(model) != identity["model_bundle_sha256"]):
                    raise ValueError("invalid detector output")
                shutil.copyfile(path, stage / "predictions.csv")
                _write_json(stage / "result.json", {k: v for k, v in result.items() if k != "predictions"})
            else:
                output.mkdir(parents=True, mode=0o700)
                shutil.copyfile(stage / "predictions.csv", output / "predictions.csv")
            result = _json(stage / "result.json")
            if (result["status"] != "SUCCESS" or result["labels_used"] is not False
                    or result["model_sha256"] != _sha256(model / "weights.pt")
                    or result["model_manifest_sha256"] != _sha256(model / "model_manifest.json")
                    or result["observation_count"] != _json(features / "graph/graph_manifest.json")["observation_count"]):
                raise ValueError("stored predictions differ from the required model or graph")
        return dict(result, predictions=str(output / "predictions.csv"), feature_key=features.name,
                    feature_cache_hit=reused, prediction_cache_hit=hit, prediction_key=key)
