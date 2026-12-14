"""In-process cache of completed Val-host detections. Never used for frozen Test."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from workflow.graph_replay import tree_sha256


def _prediction_hash(path: Path) -> str:
    if path.is_symlink() or not path.is_file():
        raise ValueError("cached graph predictions must be a regular file")
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ValidationDetectionCache:
    def __init__(self, host: Path, persistent=None):
        self.persistent = persistent
        self.host = host.resolve()
        self.records = {}

    def detect(self, run_detection, *, raw_dir, model_bundle, output_dir, **inference):
        output = Path(output_dir).resolve()
        if self.host not in output.parents:
            raise ValueError("validation detection output must be inside the private host directory")
        if output.exists():
            raise ValueError("validation detection output must be fresh")
        kwargs = dict(raw_dir=raw_dir, model_bundle=model_bundle, output_dir=output, **inference)
        # An arbitrary injected encoder can be stateful; do not memoize its calls.
        encoder = inference.get("embedding_model_dir")
        if encoder is None or inference.get("embedding_backend") is not None:
            identity = {"raw_root": str(Path(raw_dir).resolve()), "raw_sha256": tree_sha256(raw_dir),
                        "model_bundle_sha256": tree_sha256(model_bundle)}
            result = run_detection(**kwargs)
            path = Path(result["predictions"])
            if path != output / "predictions.csv":
                raise ValueError("unexpected detection file")
            return {**result, "detection_identity": identity, "cache_hit": False,
                    "predictions_sha256": _prediction_hash(path)}
        from graph.embedding import _directory_artifact_identity
        identity = {
            "raw_root": str(Path(raw_dir).resolve()), "raw_sha256": tree_sha256(raw_dir), "model_bundle_sha256": tree_sha256(model_bundle),
            "encoder_artifact_sha256": _directory_artifact_identity(encoder)[0],
            "device": inference["device"], "seed": inference["seed"], "batch_size": inference["batch_size"],
        }
        key = tuple(identity.values())
        hit = key in self.records
        if hit:
            report = self.records[key]
            if _prediction_hash(Path(report["predictions"])) != report["predictions_sha256"]:
                raise ValueError("cached graph prediction digest mismatch")
            output.mkdir(mode=0o700, parents=True)
        else:
            if self.persistent is not None:
                report = self.persistent.detect(run_detection, identity, kwargs)
            else:
                report = run_detection(**kwargs)
            path = Path(report["predictions"])
            if report.get("status") != "SUCCESS" or path != output / "predictions.csv":
                raise ValueError("incomplete detection cannot enter the validation cache")
            report = {**report, "predictions_sha256": _prediction_hash(path)}
            self.records[key] = report
        report = {**report, "cache_hit": hit, "detection_identity": identity}
        # Every round keeps a trace. The CSV path refers to the actual immutable
        # prediction on the host. The live worker receives its own separate copy.
        path = output / "detection_report.json"
        staged = output / ".detection_report.tmp"
        staged.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        staged.replace(path)
        return report
