"""Portable, no-Agent and no-training execution of a frozen graph pipeline.

The original Test harness supplies the outer network/private-data sandbox.
Each repair/conversion child also uses the existing deny-by-default stage
sandbox. Inference accepts only a local embedding snapshot.
"""
from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import shutil
import sys
import tempfile
import zipfile
from pathlib import Path
from typing import Any

from workflow.graph_replay import collect_stage_review, execute_stage, load_graph_submission, snapshot_code, tree_sha256


_GRAPH_RUNTIME_FILES = (
    "builder.py", "cell_runtime.py", "cell_models.py", "cell_sampling.py",
    "cell_training_data.py", "embedding.py", "features.py", "schema.py",
)
_MODEL_FILES = ("model_manifest.json", "weights.pt", "relation_embeddings.npy")
_BOOTSTRAP = '''from pathlib import Path
import sys
sys.dont_write_bytecode = True
root = Path(__file__).resolve().parent
sys.path[:] = [str(root / "runtime"), *[p for p in sys.path if Path(p or ".").resolve() != root]]
from workflow.graph_frozen import main
raise SystemExit(main(package_dir=root))
'''


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json(path: Path) -> dict[str, Any]:
    value = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(value, dict):
        raise ValueError("frozen manifest must be an object")
    return value


def _plain_files(root: Path) -> list[Path]:
    if root.is_symlink() or not root.is_dir():
        raise ValueError("artifact directory must be plain, with no symlink")
    result = []
    for p in sorted(root.rglob("*")):
        if p.is_symlink():
            raise ValueError("symlink in frozen artifact")
        if p.is_file():
            result.append(p)
        elif not p.is_dir():
            raise ValueError("special file in frozen artifact")
    return result


def _file_hashes(package: Path) -> dict[str, str]:
    allowed = {"pipeline", "model", "runtime", "embedding_model", "replay.py",
               "submission.json", "frozen_manifest.json", "result"}
    if any(p.name not in allowed for p in package.iterdir()):
        raise ValueError("frozen package integrity includes unexpected root artifacts")
    files = {}
    for directory in ("pipeline", "model", "runtime", "embedding_model"):
        root = package / directory
        if root.exists():
            for p in _plain_files(root):
                files[p.relative_to(package).as_posix()] = _sha(p)
    for name in ("replay.py", "submission.json"):
        p = package / name
        if p.is_symlink() or not p.is_file():
            raise ValueError("missing or symlink frozen entrypoint")
        files[name] = _sha(p)
    return files


def _check_settings(settings: dict[str, Any]) -> None:
    if (not isinstance(settings, dict) or set(settings) != {"seed", "batch_size", "device"}
            or type(settings["seed"]) is not int or settings["seed"] < 0
            or type(settings["batch_size"]) is not int or settings["batch_size"] < 1
            or settings["device"] not in ("cpu", "cuda", "mps", "auto")):
        raise ValueError("invalid frozen inference settings")


def _verify(package: Path, expected: dict[str, Any] | None = None) -> dict[str, Any]:
    manifest_path = package / "frozen_manifest.json"
    if manifest_path.is_symlink():
        raise ValueError("frozen integrity manifest is a symlink")
    manifest = _json(manifest_path)
    if (manifest.get("schema_version") != 1 or manifest.get("mode") != "frozen_no_agent_no_training"
            or (expected is not None and expected != manifest) or manifest.get("files") != _file_hashes(package)):
        raise ValueError("frozen package integrity verification failed")
    _check_settings(manifest.get("inference_config"))
    # Earlier standalone exports did not have an explicit selection record.
    if "code_sha256" in manifest:
        model = _json(package / "model/model_manifest.json")
        if (manifest["code_sha256"] != tree_sha256(package / "pipeline")
                or manifest.get("model_sha256") != manifest["files"].get("model/weights.pt")
                or manifest.get("threshold") != model.get("threshold")):
            raise ValueError("frozen detector or pipeline binding mismatch")
    return manifest


def freeze_pipeline(*, code_dir: Path, model_bundle: Path, output_dir: Path,
                    embedding_model_dir: Path | None = None, inference_config: dict[str, Any] | None = None) -> dict[str, Any]:
    """Snapshot code/model/runtime without source datasets or training entrypoints."""
    settings = {"seed": 666, "batch_size": 64, "device": "cpu", **(inference_config or {})}
    _check_settings(settings)
    if settings["device"] == "auto":
        import torch
        settings["device"] = "cuda" if torch.cuda.is_available() else "cpu"
    code, model, output = Path(code_dir).resolve(), Path(model_bundle).resolve(), Path(output_dir).resolve()
    for source in (code, model, *((Path(embedding_model_dir).resolve(),) if embedding_model_dir else ())):
        if output == source or source in output.parents:
            raise ValueError("frozen output must be outside its sources")
    if output.exists():
        raise ValueError("frozen output must be new")
    graph_submission = load_graph_submission(code)
    _plain_files(model)
    if any(not (model / name).is_file() for name in _MODEL_FILES):
        raise ValueError("model bundle is incomplete")
    from graph.cell_runtime import load_model_bundle
    source_manifest, _ = load_model_bundle(model)
    if source_manifest.get("embedding_backend", {}).get("type") == "qwen3_transformers" and embedding_model_dir is None:
        candidate = Path(source_manifest["embedding_backend"].get("model", "")).expanduser()
        if not candidate.is_dir():
            raise ValueError("a local embedding_model_dir is required for a runnable frozen Qwen pipeline")
        embedding_model_dir = candidate.resolve()
    if embedding_model_dir:
        embedding_source = Path(embedding_model_dir).resolve()
        if output == embedding_source or embedding_source in output.parents:
            raise ValueError("frozen output must be outside its embedding assets")
    if embedding_model_dir:
        _plain_files(Path(embedding_model_dir))
    output.mkdir(parents=True)
    code_hash = snapshot_code(code, output / "pipeline")
    (output / "model").mkdir()
    for name in _MODEL_FILES:
        shutil.copyfile(model / name, output / "model" / name)
    if _json(output / "model/model_manifest.json") != source_manifest:
        raise ValueError("selected detector metadata changed while freezing")
    if embedding_model_dir:
        shutil.copytree(Path(embedding_model_dir), output / "embedding_model")
        # The backend's artifact hash stays authoritative across portable paths.
        manifest_path = output / "model" / "model_manifest.json"
        bundle = _json(manifest_path)
        if bundle.get("embedding_backend", {}).get("model_artifact_sha256"):
            bundle["embedding_backend"]["model"] = "embedding_model"
            manifest_path.write_text(json.dumps(bundle, indent=2), encoding="utf-8")
    repo = Path(__file__).resolve().parents[1]
    for name in ("graph", "workflow", "agent"):
        root = output / "runtime" / name
        root.mkdir(parents=True)
        (root / "__init__.py").write_text("", encoding="utf-8")
    for name in _GRAPH_RUNTIME_FILES:
        shutil.copyfile(repo / "graph" / name, output / "runtime" / "graph" / name)
    workflow_files = ["graph_frozen.py", "graph_replay.py"]
    if graph_submission.schema_version == 2:
        workflow_files.append("graph_pseudo.py")
    for name in workflow_files:
        shutil.copyfile(repo / "workflow" / name, output / "runtime" / "workflow" / name)
    shutil.copyfile(repo / "agent" / "harness_sandbox.py", output / "runtime" / "agent" / "harness_sandbox.py")
    shutil.copyfile(repo / "agent/linux_graph_sandbox.py", output / "runtime/agent/linux_graph_sandbox.py")
    (output / "replay.py").write_text(_BOOTSTRAP, encoding="utf-8")
    submission = {"schema_version": 1, "result_root": "result", "replay": {
        "argv": ["python", "replay.py", "--raw-root", "{raw_root}", "--output-dir", "{output_dir}"]}}
    (output / "submission.json").write_text(json.dumps(submission, indent=2), encoding="utf-8")
    files = _file_hashes(output)
    if any(files["model/" + name] != digest for name, digest in source_manifest["files"].items()):
        raise ValueError("selected detector changed while freezing")
    selection = {"code_sha256": code_hash, "model_sha256": files["model/weights.pt"],
                 "threshold": source_manifest["threshold"], "inference_config": settings}
    manifest = {"schema_version": 1, "mode": "frozen_no_agent_no_training", **selection, "files": files}
    (output / "frozen_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return {"status": "SUCCESS", "frozen_package": str(output), **selection,
            "frozen_manifest_sha256": _sha(output / "frozen_manifest.json"), "file_count": len(files)}


class _LocalDetector:
    def __init__(self, package: Path, settings: dict[str, Any]):
        self.embedding_model = package / "embedding_model"
        self.settings = settings

    def detect(self, raw_root: Path, model_bundle: Path, output_dir: Path) -> dict[str, Any]:
        from graph.cell_runtime import run_detection
        return run_detection(raw_dir=raw_root, model_bundle=model_bundle, output_dir=output_dir,
                             embedding_model_dir=self.embedding_model, **self.settings)


async def replay_frozen(*, package_dir: Path, raw_dir: Path, output_dir: Path,
                        backend: Any = None, stage_executor: Any = execute_stage) -> dict[str, Any]:
    """Execute detection -> repair -> conversion once, preserving frozen assets.

    `backend` is the inference boundary; no adaptation interface is exposed here.
    Logs, detection graphs and intermediate tables live only in a temporary
    scratch directory, never in the final data package.
    """
    package, raw, output = Path(package_dir).resolve(), Path(raw_dir).resolve(), Path(output_dir).resolve()
    before = _verify(package)
    if not raw.is_dir() or output.exists() or output == raw or raw in output.parents:
        raise ValueError("frozen replay requires an input directory and fresh output outside it")
    if package in output.parents and output != package / "result":
        raise ValueError("output within a frozen package must use its declared result directory")
    for name in ("pipeline", "model", "runtime", "embedding_model"):
        immutable = package / name
        if output == immutable or immutable in output.parents:
            raise ValueError("replay output overlaps frozen assets")
    output.parent.mkdir(parents=True, exist_ok=True)
    submission = load_graph_submission(package / "pipeline")
    detector = backend or _LocalDetector(package, before["inference_config"])
    reviewed = submission.schema_version == 2
    raw_hash = tree_sha256(raw) if reviewed else None
    detection_artifact = {}
    with tempfile.TemporaryDirectory(prefix="graph-frozen-") as temporary:
        scratch = Path(temporary)
        report = detector.detect(raw, package / "model", scratch / "detection")
        predictions = Path(report["predictions"])
        _verify(package, before)
        review_path = scratch / "reviews.csv"
        await stage_executor(workdir=package / "pipeline", argv=submission.repair_argv,
                             raw_root=raw, predictions=predictions, output_dir=scratch / "repaired",
                             runtime_dir=scratch / "repair_runtime",
                             **({"review_path": review_path} if reviewed else {}))
        if reviewed:
            from workflow.graph_pseudo import select_reviewed_cells
            combined = select_reviewed_cells(
                raw_dir=raw, repaired_dir=scratch / "repaired", predictions_before=predictions,
                reviews_path=review_path, output_dir=scratch / "review_decisions", train_passed=None)
        converted = scratch / "converted" if reviewed else output
        await stage_executor(workdir=package / "pipeline", argv=submission.convert_argv,
                             raw_root=scratch / "repaired", predictions=predictions, output_dir=converted,
                             runtime_dir=scratch / "convert_runtime")
        _verify(package, before)
        if reviewed:
            # The outer Test harness retains only the result directory. Keep its
            # reference-table scoring independent from the Cell-level detections.
            summary = {key: combined[key] for key in ("cell_count", "reviewed_count", "changed_count",
                                                       "review_outcomes", "charttime_coverage")}
            summary.update(evidence_schema_version=2, model_sha256=before["files"]["model/weights.pt"],
                           code_sha256=before.get("code_sha256"), threshold=before.get("threshold"),
                           inference_config=before["inference_config"], raw_sha256=raw_hash,
                           frozen_manifest_sha256=_sha(package / "frozen_manifest.json"))
            archive_name = "graph_detection.zip"
            descriptor = os.open(converted / archive_name, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
            with (os.fdopen(descriptor, "wb") as stream,
                  zipfile.ZipFile(stream, mode="w", compression=zipfile.ZIP_DEFLATED) as archive):
                archive.write(combined["combined_predictions"], arcname="combined_predictions.csv")
                archive.writestr("summary.json", json.dumps(summary, ensure_ascii=False, indent=2))
            # Publish tables and decisions together, including across filesystems.
            with tempfile.TemporaryDirectory(prefix=".graph-result-", dir=output.parent) as publish:
                ready = Path(publish) / "result"
                shutil.move(str(converted), str(ready))
                ready.rename(output)
            detection_artifact = {"detection_archive": str(output / archive_name),
                                  "combined_predictions_member": "combined_predictions.csv",
                                  "detection_summary": summary}
    return {"status": "SUCCESS", "model_sha256": before["files"]["model/weights.pt"],
            "output_dir": str(output), "training_performed": False, "agent_called": False,
            **detection_artifact}


def _network_is_denied() -> bool:
    """Ask macOS whether the current process is already denied all networking.

    A deny-default Test sandbox cannot apply a second sandbox profile. Its child
    processes inherit the exact parent policy, so no new profile is necessary.
    """
    if sys.platform == "linux":
        from agent.linux_graph_sandbox import network_is_denied
        return network_is_denied()
    if sys.platform != "darwin":
        return False
    import ctypes
    try:
        library = ctypes.CDLL("/usr/lib/libsandbox.dylib")
        check = library.sandbox_check
        check.argtypes = (ctypes.c_int, ctypes.c_char_p, ctypes.c_int)
        check.restype = ctypes.c_int
        return check(os.getpid(), b"network-outbound", 0) == 1
    except (OSError, AttributeError):
        return False


async def _execute_inherited_stage(*, workdir: Path, argv: tuple[str, ...], raw_root: Path,
                                   predictions: Path | None, output_dir: Path, runtime_dir: Path,
                                   timeout_seconds: float | None = None, review_path: Path | None = None) -> None:
    """Run a child under the existing Test policy; never remove its restrictions."""
    if not _network_is_denied():
        raise RuntimeError("an inherited network-denying sandbox is required")
    runtime_dir.mkdir(parents=True, exist_ok=False)
    if output_dir.exists() or raw_root.resolve() in output_dir.resolve().parents:
        raise ValueError("stage output must be fresh and outside its input")
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    home, scratch = runtime_dir / "home", runtime_dir / "tmp"
    home.mkdir()
    scratch.mkdir()
    values = {"python": sys.executable, "raw_root": str(raw_root), "predictions": str(predictions or ""), "output_dir": str(output_dir)}
    command = [sys.executable, *[arg.format_map(values) for arg in argv[1:]]]
    env = {"HOME": str(home), "TMPDIR": str(scratch), "PATH": os.defpath,
           "PYTHONDONTWRITEBYTECODE": "1", "LANG": "en_US.UTF-8"}
    if review_path is not None:
        env["GRAPH_REVIEW_PATH"] = str(scratch / "reviews.csv")
    with (runtime_dir / "stdout.log").open("wb") as stdout, (runtime_dir / "stderr.log").open("wb") as stderr:
        # The host enforces its configured replay deadline on this process group.
        # Keep both stages in it so an interrupted Test also reaps the active child.
        process = await asyncio.create_subprocess_exec(*command, cwd=str(workdir), env=env,
                                                       stdout=stdout, stderr=stderr)
        try:
            await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            try:
                process.kill()
            except ProcessLookupError:
                pass
            await process.wait()
            raise
    if process.returncode != 0:
        raise RuntimeError(f"frozen stage failed (exit {process.returncode})")
    if not output_dir.is_dir() or output_dir.is_symlink() or any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in output_dir.rglob("*")):
        raise ValueError("frozen stage did not create a plain output directory")
    if review_path is not None:
        collect_stage_review(scratch, review_path)


def main(*, package_dir: Path | None = None, backend: Any = None) -> int:
    parser = argparse.ArgumentParser(description="Replay a frozen R-GCN repair/conversion pipeline, without an Agent or training.")
    parser.add_argument("--raw-root", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    args = parser.parse_args()
    package = package_dir or Path.cwd()
    report = asyncio.run(replay_frozen(package_dir=package, raw_dir=args.raw_root, output_dir=args.output_dir, backend=backend,
                                       stage_executor=_execute_inherited_stage if _network_is_denied() else execute_stage))
    print(json.dumps(report, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
