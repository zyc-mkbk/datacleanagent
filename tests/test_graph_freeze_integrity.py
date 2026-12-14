"""Synthetic frozen graph lifecycle. No pretrained weights, API or patient data."""
import asyncio
from dataclasses import replace
import hashlib
import json
import shutil
import sys
from types import SimpleNamespace
import zipfile

import pytest

from agent.test_harness import (ScoreExecution, TestHarness, TestHarnessConfig, TestPreflight,
                                TestPreflightConfig, TestReplayExecution)
from workflow.graph_frozen import freeze_pipeline, replay_frozen
from workflow.graph_replay import tree_sha256


TABLES = {f"table_{n:02d}.csv" for n in range(12)}


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, default=str) if isinstance(value, dict) else value)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def example(tmp, monkeypatch):
    code, model, val = tmp / "code", tmp / "model", tmp / "val"
    write(code / "stages.py", "# synthetic\n")
    write(code / "graph_submission.json", {
        "schema_version": 2, "code_files": ["stages.py"],
        "repair": {"argv": ["python", "stages.py", "{raw_root}", "{predictions}", "{output_dir}"]},
        "convert": {"argv": ["python", "stages.py", "{raw_root}", "{output_dir}"]},
    })
    weights = ("weights.pt", "relation_embeddings.npy")
    for name in weights:
        write(model / name, "fixture")
    write(model / "model_manifest.json", {"threshold": 0.5, "architecture": {"input_dim": 4},
                                        "files": {name: digest(model / name) for name in weights}})
    runtime = SimpleNamespace(load_model_bundle=lambda path: (read(path / "model_manifest.json"), None))
    monkeypatch.setitem(sys.modules, "graph.cell_runtime", runtime)
    snapshot = val / "host/reproducible_snapshot"
    frozen = freeze_pipeline(code_dir=code, model_bundle=model, output_dir=snapshot)
    assert frozen["code_sha256"] == tree_sha256(code)
    assert frozen["model_sha256"] == digest(model / "weights.pt")
    assert frozen["frozen_manifest_sha256"] == digest(snapshot / "frozen_manifest.json")
    assert not (snapshot / "runtime/graph/cell_adaptation.py").exists()
    assert not (snapshot / "runtime/agent/runtime.py").exists()
    dataset, evaluation = tmp / "dataset", tmp / "evaluation.json"
    train, test = dataset / "train/raw", dataset / "test/raw"
    write(train / "source.csv", "n\n1\n")
    write(test / "source.csv", "n\n2\n")
    for split in ("train", "test"):
        (dataset / split / "reference").mkdir()
    write(evaluation, {"files": {name: {"key_columns": ["n"]} for name in sorted(TABLES)}})
    write(dataset / "v2_rawerror_k29_final_report.json",
          {"name": "dataset", "splits": {"test": {"total_cells": 1, "total_rows": 1}}})
    write(val / "host/run_manifest.json", {
        "mode": "graph_adaptive_val", "train_raw_sha256": tree_sha256(train),
        "validation_raw_sha256": "a" * 64, "train_reference": dataset / "train/reference",
        "evaluation_manifest_sha256": digest(evaluation), "configuration": {
            "experiment_dir": val, "evaluation_manifest": evaluation, "train_raw": train,
            "benchmark_profile": "k29-1p6", **frozen["inference_config"]},
    })
    write(val / "host/run_report.json", {
        "status": "SUCCESS_REPRODUCIBLE", "reproducible_snapshot": snapshot,
        "best_score": 0.9, "reproducible_score": 0.9,
        **{k: frozen[k] for k in ("code_sha256", "model_sha256", "frozen_manifest_sha256", "threshold")},
    })
    phases = []

    def detect(raw, bundle, output):
        assert raw in (train, test)
        assert digest(bundle / "weights.pt") == frozen["model_sha256"]
        write(output / "flags.csv", "table,raw_row_index,column,dirty_score,threshold,prediction\nsource,1,n,0.2,0.5,0\n")
        return {"predictions": output / "flags.csv"}

    async def stage(*, raw_root, output_dir, review_path=None, **_):
        if review_path:
            shutil.copytree(raw_root, output_dir)
            write(review_path, "table,raw_row_index,column,decision,original_value,repaired_value,repair_confirmed\n")
        else:
            for name in TABLES:
                write(output_dir / name, (raw_root / "source.csv").read_text())

    async def replay(request):
        phases.append(request.phase)
        assert request.train_reference is None
        result = request.retained_result_root
        report = await replay_frozen(package_dir=request.frozen_snapshot, raw_dir=request.raw_root, output_dir=result,
                                     backend=SimpleNamespace(detect=detect), stage_executor=stage)
        assert not report["agent_called"] and not report["training_performed"]
        return TestReplayExecution("SUCCESS", 0, "", "", 1.0, result, 0, 0)

    async def score(*args):
        phases.append("score")
        return ScoreExecution("SUCCESS", 0, "", 0.1, {"metrics": {"composite_score": 0.8}})

    pre = TestPreflightConfig(tmp, val, tmp / "preflight", train)
    cfg = TestHarnessConfig(tmp, val, tmp / "preflight/host/preflight_attestation.json",
                            tmp / "test", test, dataset / "test/reference", evaluation)
    return SimpleNamespace(snapshot=snapshot, pre=pre, cfg=cfg, phases=phases, replay=replay, score=score,
                           marker=tmp / "test/host/test_started.json")


def preflight(run):
    result = asyncio.run(TestPreflight(run.pre, replay_runner=run.replay).run())
    assert result.status == "SUCCESS" and result.attestation == run.cfg.preflight_attestation
    assert run.phases == ["preflight"]


def execute(run, **kwargs):
    return asyncio.run(TestHarness(replace(run.cfg, **kwargs), replay_runner=run.replay, score_runner=run.score).run())


def test_frozen_graph_runs_once_and_binds_summary_to_selected_pair(tmp_path, monkeypatch):
    run = example(tmp_path, monkeypatch)
    preflight(run)
    result = execute(run)
    assert result.status == "SUCCESS" and result.test_execution_count == 1
    assert {p.name for p in result.result_package.iterdir()} == TABLES | {"graph_detection.zip"}
    with zipfile.ZipFile(result.result_package / "graph_detection.zip") as archive:
        assert set(archive.namelist()) == {"summary.json", "combined_predictions.csv"}
        summary = json.loads(archive.read("summary.json"))
        assert summary["threshold"] == 0.5 and summary["raw_sha256"] == tree_sha256(run.cfg.test_raw)
        assert summary["code_sha256"] == tree_sha256(run.snapshot / "pipeline")
        assert summary["model_sha256"] == digest(run.snapshot / "model/weights.pt")
    original = run.marker.read_bytes()
    with pytest.raises(ValueError, match="new and empty"):
        execute(run)
    with pytest.raises(ValueError, match="already reserved"):
        execute(run, test_experiment=tmp_path / "different")
    assert run.marker.read_bytes() == original and not (tmp_path / "different").exists()
    assert run.phases == ["preflight", "test_replay", "score"]


@pytest.mark.parametrize("name", ["pipeline/stages.py", "model/weights.pt", "model/model_manifest.json",
                                  "runtime/workflow/graph_replay.py", "runtime/workflow/__pycache__/unexpected.pyc",
                                  "frozen_manifest.json", "score", "train"])
def test_changed_selected_artifact_rejected_before_preflight(tmp_path, monkeypatch, name):
    run = example(tmp_path, monkeypatch)
    if name == "frozen_manifest.json":
        manifest = read(run.snapshot / name)
        manifest["inference_config"]["seed"] += 1
        write(run.snapshot / name, manifest)
    elif name == "score":
        path = run.snapshot.parent / "run_report.json"
        write(path, {**read(path), "reproducible_score": 0.85})
    elif name == "train":
        write(run.pre.preflight_raw / "source.csv", "n\n0\n")
    elif name == "model/model_manifest.json":
        path = run.snapshot / name
        write(path, {**read(path), "threshold": 0.99})
    else:
        write(run.snapshot / name, "changed")
    with pytest.raises(ValueError, match="frozen|Train raw"):
        asyncio.run(TestPreflight(run.pre, replay_runner=run.replay).run())
    assert not run.phases and not run.cfg.preflight_attestation.exists() and not run.marker.exists()


@pytest.mark.parametrize("reason", ["full", "no_proof", "modified_proof", "swapped_proof", "weights", "evaluation"])
def test_graph_test_guards_do_not_consume_attempt(tmp_path, monkeypatch, reason):
    run = example(tmp_path / "experiment", monkeypatch)
    preflight(run)
    proof = run.cfg.preflight_attestation
    if reason == "full":
        monkeypatch.setattr("workflow.graph_capacity.shutil.disk_usage", lambda _: SimpleNamespace(free=0))
    elif reason == "no_proof":
        run.cfg = replace(run.cfg, preflight_attestation=None)
    elif reason == "modified_proof":
        write(proof, {**read(proof), "output_file_count": 42})
    elif reason == "swapped_proof":
        other = example(tmp_path / "other", monkeypatch)
        preflight(other)
        assert read(proof)["frozen_snapshot_sha256"] == read(other.cfg.preflight_attestation)["frozen_snapshot_sha256"]
        shutil.copyfile(other.cfg.preflight_attestation, proof)
    elif reason == "weights":
        write(run.snapshot / "model/weights.pt", "changed")
    elif reason == "evaluation":
        write(run.cfg.evaluation_manifest, {})
    with pytest.raises(ValueError, match="空间检查未通过|attestation|evaluation manifest"):
        execute(run)
    assert not run.marker.exists() and not (run.snapshot.parent / "test_reservation.json").exists()
    assert run.phases == ["preflight"]


@pytest.mark.parametrize("defect", ["missing_table", "missing_archive", "wrong_raw"])
def test_incomplete_or_mismatched_preflight_does_not_issue_proof(tmp_path, monkeypatch, defect):
    run = example(tmp_path, monkeypatch)

    async def corrupt(request):
        replay = await run.replay(request)
        result = replay.result_root
        if defect == "missing_table":
            (result / "table_00.csv").unlink()
        elif defect == "missing_archive":
            (result / "graph_detection.zip").unlink()
        else:
            write(request.raw_root / "source.csv", "n\n9\n")
        return replay

    result = asyncio.run(TestPreflight(run.pre, replay_runner=corrupt).run())
    assert result.status == "PREFLIGHT_FAILED" and result.replay_status == "INVALID_OUTPUT"
    assert not run.cfg.preflight_attestation.exists() and not run.marker.exists()


def test_capacity_recheck_prevents_replacing_archived_counts(tmp_path, monkeypatch):
    from workflow.graph_capacity import check_test_capacity
    run = example(tmp_path, monkeypatch)
    preflight(run)
    capacity = check_test_capacity(test_raw=run.cfg.test_raw, output_dir=run.cfg.test_experiment,
                                   frozen_snapshot=run.snapshot)
    write(run.cfg.preflight_attestation.parent / "test_capacity.json", capacity)
    report = tmp_path / "dataset/v2_rawerror_k29_final_report.json"
    write(report, {**read(report), "revision": 2})
    with pytest.raises(ValueError, match="capacity metadata changed"):
        execute(run)
    assert run.phases == ["preflight"] and not run.marker.exists()
