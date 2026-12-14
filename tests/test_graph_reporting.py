"""Offline K29 graph scoring. All rows, logs and snapshots below are synthetic."""
import asyncio
import csv
import io
import os
import sys
import json
import shutil
from types import SimpleNamespace
import zipfile

import pytest

from agent.harness import directory_sha256
from agent.test_harness import ScoreExecution, TestHarness, TestReplayExecution, _GraphBinding
from benchmarks import reporting
from benchmarks.profiles import PROJECT, PROFILES, digest
from graph import __main__ as cli
from scoring.graph_reporting import GraphReports
from workflow.graph_frozen import _file_hashes
from workflow.graph_replay import tree_sha256

HARNESS_RUN = TestHarness.run


def put(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, default=str), encoding="utf-8")


def write_row(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, data)
        writer.writeheader()
        writer.writerow(data)


def make_archive(package, raw, model):
    stream = io.StringIO()
    writer = csv.writer(stream)
    writer.writerow(["table", "raw_row_index", "column", "prediction", "decision_source",
                     "graph_prediction", "repair_applied", "repaired_value"])
    cells = 0
    for table in sorted(raw.rglob("*.csv")):
        name = table.relative_to(raw).with_suffix("").as_posix()
        with table.open() as handle:
            for field in next(csv.reader(handle)):
                repair = int(name == "icu/chartevents" and field == "valuenum")
                writer.writerow([name, 1, field, repair, "agent_error" if repair else "agent_clean",
                                 0, repair, "120" if repair else ""])
                cells += 1
    snapshot = package.parent / "frozen_snapshot"
    manifest = reporting.read_json(snapshot / "frozen_manifest.json")
    with zipfile.ZipFile(package / "graph_detection.zip", "w") as zip_file:
        zip_file.writestr("combined_predictions.csv", stream.getvalue())
        zip_file.writestr("summary.json", json.dumps(dict(evidence_schema_version=2, cell_count=cells,
                          changed_count=1, raw_sha256=tree_sha256(raw), model_sha256=model,
                          frozen_manifest_sha256=digest(snapshot / "frozen_manifest.json"),
                          code_sha256=manifest["code_sha256"], threshold=manifest["threshold"],
                          inference_config=manifest["inference_config"])))


@pytest.fixture
def fixture(tmp_path, monkeypatch):
    root = tmp_path.resolve()
    dirty, clean = root / "synthetic", root / "clean"
    val, host = root / "run/val", root / "run/test/host"
    snapshot = val / "host/reproducible_snapshot"
    package = host / "test_result_package"
    spec = {**PROFILES["k29-1p6"], "keys_sha256": {}}
    put(dirty / spec["dataset_manifest"], {"synthetic": True})
    spec["dataset_manifest_sha256"] = digest(dirty / spec["dataset_manifest"])
    monkeypatch.setitem(PROFILES, "k29-1p6", spec)
    evaluation = PROJECT / "evaluation_manifests" / spec["evaluation_manifest"]
    tables = reporting.read_json(evaluation)["files"]
    names = {"admissions.csv": "hosp/admissions.csv", "diagnoses.csv": "hosp/diagnoses_icd.csv",
             "demographics.csv": "hosp/patients.csv"}
    for i, split in enumerate(("train", "validation", "test"), 1):
        source = dirty / split
        baseline = clean / ("val" if split == "validation" else split)
        for folder in (source, baseline):
            write_row(folder / "keys.csv", {"hadm_id": str(i)})
        spec["keys_sha256"][split] = digest(source / "keys.csv")
        for filename, item in tables.items():
            reference = {k: str(i) for k in item["key_columns"]}
            row = reference.copy()
            original = reference.copy()
            if filename == "icu/chartevents.csv":
                row["valuenum"], original["valuenum"], reference["valuenum"] = "700", "100", "120"
            write_row(source / "raw" / names.get(filename, filename), row)
            write_row(baseline / "raw" / names.get(filename, filename), original)
            write_row(source / "reference" / filename, reference)
            if split == "test":
                write_row(package / filename, reference)
    location = dict(raw_file="icu/chartevents.csv", raw_row_index=0, column="valuenum", source_error_id="private-id")
    write_row(dirty / "test/modification_log.csv", dict(**location, operation="cell_update", clean_value="120",
              dirty_value="700", error_subtype="mimic_native_synthetic"))
    write_row(dirty / "test/mimic_native_error_log.csv", dict(**location, split="test", raw_dirty_value="700",
              repaired_value="120", detection_mode="T2_impossible", also_had_injection="yes"))
    shutil.copyfile(dirty / "test/modification_log.csv", dirty / "test/modification_log_reference_columns.csv")
    prompt = root / "prompt.md"
    prompt.write_text("Synthetic graph prompt")
    settings = dict(device="cpu", seed=666, batch_size=64)
    cfg = SimpleNamespace(**settings, benchmark_profile="k29-1p6", project_root=PROJECT, experiment_dir=val,
                          model_bundle=root / "model", source_graph_dir=root / "source_graph",
                          source_supervision_dir=root / "source_labels", source_embedding_dir=root / "source_embeddings",
                          evaluation_manifest=evaluation, train_raw=dirty / "train/raw",
                          train_reference=dirty / "train/reference", validation_raw=dirty / "validation/raw",
                          validation_gold=dirty / "validation/reference")
    args = SimpleNamespace(config=root / "config.json", stage="rescore", prompt_file=prompt,
                           test_raw=dirty / "test/raw", test_gold=dirty / "test/reference",
                           clean_root=clean, scoring_timeout=120)
    put(args.config, vars(cfg))
    cfg = cli.load_config(args.config)
    put(val / "host/run_manifest.json", dict(mode="graph_adaptive_val", configuration=vars(cfg),
        evaluation_manifest_sha256=digest(evaluation), prompt_sha256=digest(prompt), train_reference=cfg.train_reference,
        train_raw_sha256=tree_sha256(cfg.train_raw), validation_raw_sha256=tree_sha256(cfg.validation_raw)))
    put(snapshot / "model/weights.pt", {"mock": True})
    put(snapshot / "model/model_manifest.json", {"architecture": {"input_dim": 1}, "threshold": 0.5})
    put(snapshot / "submission.json", {"mock": True})
    put(snapshot / "replay.py", {})
    put(snapshot / "pipeline/graph_submission.json", {"mock": True})
    model = digest(snapshot / "model/weights.pt")
    put(snapshot / "frozen_manifest.json", dict(schema_version=1, mode="frozen_no_agent_no_training",
        code_sha256=tree_sha256(snapshot / "pipeline"), model_sha256=model, threshold=0.5,
        inference_config=settings, files=_file_hashes(snapshot)))
    put(val / "host/run_report.json", dict(frozen_manifest_sha256=digest(snapshot / "frozen_manifest.json"),
        status="SUCCESS_REPRODUCIBLE", best_score=0.9, reproducible_score=0.9, threshold=0.5,
        code_sha256=tree_sha256(snapshot / "pipeline"), model_sha256=model, reproducible_snapshot=snapshot))
    frozen = directory_sha256(snapshot)
    shutil.copytree(snapshot, host / "frozen_snapshot")
    attestation = val.parent / "preflight/host/preflight_attestation.json"
    graph = _GraphBinding.load(snapshot)
    graph.reserve(host.parent, frozen)
    put(attestation, dict(schema_version=1, status="SUCCESS", frozen_snapshot_sha256=frozen, graph=graph.identity))
    put(attestation.parent / "run_report.json", dict(status="SUCCESS", replay_status="SUCCESS",
        preflight_attestation_sha256=digest(attestation)))
    put(host / "run_manifest.json", dict(mode="strict_one_shot_test", validation_experiment=val, graph=graph.identity,
        test_raw=args.test_raw, evaluation_manifest_sha256=digest(evaluation),
        frozen_snapshot_sha256=frozen, preflight_attestation_sha256=digest(attestation)))
    put(host / "run_report.json", dict(status="SUCCESS", scored=True, replay_status="SUCCESS",
        test_execution_count=1, score=1, result_package=package, frozen_snapshot_sha256=frozen))
    put(host / "scoring_started.json", dict(frozen_snapshot_sha256=frozen))
    put(host / "test_started.json", dict(frozen_snapshot_sha256=frozen))
    put(host / "score_report.json", {"metrics": {"composite_score": 1}})
    make_archive(package, args.test_raw, model)
    GraphReports(cfg, args).seal(package)

    async def never_run(*args, **kwargs):
        pytest.fail("rescore must not start a replay or an Agent")

    monkeypatch.setattr(cli.TestHarness, "run", never_run)
    monkeypatch.setattr(cli.GraphValidationRunner, "run", never_run)
    monkeypatch.setattr(cli, "replay_graph", never_run)
    return cfg, args, host


def test_all_calibers_and_score_only_recovery(fixture, monkeypatch, tmp_path):
    cfg, args, host = fixture
    marker = digest(host / "test_started.json")
    assert asyncio.run(cli.execute(args)) == 0
    reports = host / "error_metrics"
    summary = reporting.read_json(host / "joint_report.json")
    assert summary["composite"] == dict(validation=0.9, validation_replay=0.9, test=1)
    group = summary["groups"]["all"]
    assert group["graph"]["fn"] == 1
    assert group["combined"]["f1"] == group["repair"]["f1"] == 1
    assert set(summary["historical"]) == {"goldv29", "v29", "str", "oldsw", "old", "goldstr", "goldold"}
    markdown = (host / "joint_report.md").read_text()
    assert all(key in markdown for key in (*reporting.CALIBERS, "未生成", "原生", "1.000000"))
    assert "private-id" not in markdown and str(tmp_path) not in markdown
    assert summary["historical_log"] == "modification_log_reference_columns.csv"
    assert summary["native_string"] == dict(n_native_cells=1, repair_rate=1, detection_rate=1)
    assert all(key not in json.dumps(summary) for key in ("private-id", str(tmp_path), "hadm_id", "dirty_value"))
    ordinary = tmp_path / "plain"
    ordinary.mkdir()
    inputs = GraphReports(cfg, args).inputs
    reporting.mimic_reports(inputs, host / "test_result_package", ordinary, tmp_path / "cache")
    for name, metric in summary["historical"].items():
        baseline = reporting.read_json(ordinary / f"{name}.json")
        assert metric["detection"] == baseline["detection"]
        assert metric["repair"] == baseline["repair"]
        assert metric["detection"]["F1"] == metric["repair"]["F1"] == 1
    assert summary["historical"]["goldv29"]["clean_from_gold"]
    assert not summary["historical"]["str"]["numeric_compare"]
    assert not summary["historical"]["oldsw"]["recover_clean_key"]
    calls = []
    original = reporting.scorer

    def track(module, *args):
        calls.append(module)
        return original(module, *args)
    monkeypatch.setattr(reporting, "scorer", track)
    (reports / "goldv29.json").unlink()
    assert asyncio.run(cli.execute(args)) == 0
    assert calls == ["compute_error_metrics"]
    calls.clear()
    assert asyncio.run(cli.execute(args)) == 0
    assert not calls and digest(host / "test_started.json") == marker
    assert reporting.read_json(host / "joint_report.json") == summary


@pytest.mark.parametrize("change", [
    "prompt", "keys", "gold", "package", "zip", "snapshot", "test_val", "report",
    "reservation", "raw", "log", "native_log", "manifest", "validation_raw", "attestation",
])
def test_reject_mismatched_source(fixture, change):
    cfg, args, host = fixture
    target = {"prompt": args.prompt_file, "keys": args.test_raw.parent / "keys.csv",
              "gold": args.test_gold / "admissions.csv", "package": host / "test_result_package/cohort.csv",
              "zip": host / "test_result_package/graph_detection.zip", "snapshot": host / "frozen_snapshot/model/weights.pt",
              "reservation": cfg.experiment_dir / "host/test_reservation.json", "raw": args.test_raw / "hosp/admissions.csv",
              "log": args.test_raw.parent / "modification_log_reference_columns.csv",
              "native_log": args.test_raw.parent / "mimic_native_error_log.csv",
              "manifest": args.test_raw.parent.parent / PROFILES[cfg.benchmark_profile]["dataset_manifest"],
              "validation_raw": cfg.validation_raw / "hosp/admissions.csv",
              "attestation": cfg.experiment_dir.parent / "preflight/host/preflight_attestation.json"}
    if change in target:
        target[change].write_bytes(b"modified")
    else:
        path = host / ("run_manifest.json" if change == "test_val" else "run_report.json")
        put(path, {**reporting.read_json(path), "validation_experiment": cfg.experiment_dir.parent, "test_execution_count": 2})
    with pytest.raises(ValueError):
        asyncio.run(cli.execute(args))
    assert not (host / "joint_report.json").exists()


def test_interrupted_score_keeps_one_shot_and_recovers_from_cli(fixture, monkeypatch, tmp_path):
    cfg, args, host = fixture
    source = tmp_path / "synthetic_replay"
    host.parent.rename(source)
    (cfg.experiment_dir / "host/test_reservation.json").rename(source / "reservation.json")
    args.stage, args.replay_timeout = "test", 60
    args.capacity_report = args.test_raw.parent.parent / "synthetic_counts.json"
    put(args.capacity_report, {"name": args.test_raw.parent.parent.name,
                               "splits": {"test": {"total_cells": 90, "total_rows": 12}}})
    calls = []

    async def replay(request):
        calls.append("replay")
        shutil.copytree(source / "host/test_result_package", request.retained_result_root)
        return TestReplayExecution("SUCCESS", 0, "", "", 0.2, request.retained_result_root, 12, 80)

    async def scoring(self, result, gold, evaluation, timeout):
        assert result == host / "test_result_package"
        assert gold == args.test_gold and evaluation == cfg.evaluation_manifest
        calls.append("score")
        if calls.count("score") == 1:
            raise asyncio.CancelledError()
        return ScoreExecution("SUCCESS", 0, "", 0.1, {"metrics": {"composite_score": 1}})

    monkeypatch.setattr(cli.TestHarness, "run", HARNESS_RUN)
    monkeypatch.setattr(cli, "replay_graph", replay)
    monkeypatch.setattr(cli.TestHarness, "_run_score", scoring)
    monkeypatch.setattr(cli, "cell_report", lambda *args: True)
    assert asyncio.run(cli.execute(args)) == 1
    assert calls == ["replay", "score"]
    assert reporting.read_json(host / "run_report.json")["status"] == "INTERRUPTED"
    marker = digest(host / "test_started.json")
    args.stage = "rescore"
    monkeypatch.setattr(sys, "argv", ["dataclean graph", "rescore", "--config", str(args.config),
                        "--prompt-file", str(args.prompt_file), "--test-raw", str(args.test_raw),
                        "--test-gold", str(args.test_gold), "--clean-root", str(args.clean_root)])
    before = os.umask(0o077)
    try:
        assert cli.main() == 0
    finally:
        os.umask(before)
    assert asyncio.run(cli.execute(args)) == 0
    assert calls == ["replay", "score", "score"]
    assert digest(host / "test_started.json") == marker
    assert reporting.read_json(host / "run_report.json")["test_execution_count"] == 1
    assert reporting.read_json(host / "joint_report.json")["composite"]["test"] == 1
    args.stage = "test"
    with pytest.raises(ValueError, match="new and empty"):
        asyncio.run(cli.execute(args))
    assert calls == ["replay", "score", "score"]


def test_canceled_historical_scoring_reuses_one_private_index(fixture, monkeypatch):
    _, args, host = fixture
    original = reporting.scorer
    calls = []

    def interrupt_once(module, *params):
        calls.append(module)
        if module == "compute_error_metrics" and calls.count(module) == 3:
            raise InterruptedError("simulate scoring interruption")
        return original(module, *params)

    monkeypatch.setattr(reporting, "scorer", interrupt_once)
    with pytest.raises(InterruptedError):
        asyncio.run(cli.execute(args))
    metrics = host / "error_metrics"
    assert (metrics / "goldv29.json").is_file() and (metrics / "v29.json").is_file()
    assert not (metrics / "str.json").exists() and not (host / "joint_report.json").exists()
    assert (host / ".graph_indexes").stat().st_mode & 0o077 == 0
    assert asyncio.run(cli.execute(args)) == 0
    assert calls.count("build_eval_cache") == 1
    assert calls.count("compute_error_metrics") == 8  # 7 completed, 1 interrupted.
    assert calls.count("eval_native_cells") == 1
    assert reporting.read_json(host / "joint_report.json")["test_execution_count"] == 1


def test_reject_unmatched_graph_model_and_source(fixture):
    cfg, args, host = fixture
    package = host / "test_result_package"
    make_archive(package, args.test_raw, "0" * 64)
    (host / "graph_result_seal.json").unlink()
    GraphReports(cfg, args).seal(package)
    with pytest.raises(ValueError, match="冻结组合"):
        asyncio.run(cli.execute(args))
    assert not (host / "joint_report.json").exists()
    put(args.config, {**vars(cfg), "benchmark_profile": ""})
    with pytest.raises(ValueError, match="benchmark_profile"):
        asyncio.run(cli.execute(args))


def test_only_historical_reports_use_reference_columns_log(fixture):
    cfg, args, host = fixture
    package = host / "test_result_package"
    graph = reporting.read_json(host / "run_manifest.json")["graph"]
    raw = args.test_raw / "hosp/admissions.csv"
    clean = args.clean_root / "test/raw/hosp/admissions.csv"
    write_row(raw, {"hadm_id": "3", "dropped": "dirty"})
    write_row(clean, {"hadm_id": "3", "dropped": "original"})
    with (args.test_raw.parent / "modification_log.csv").open("a", newline="") as handle:
        csv.writer(handle).writerow(["hosp/admissions.csv", 0, "dropped", "", "cell_update", "original", "dirty", ""])
    make_archive(package, args.test_raw, graph["model_sha256"])
    (host / "graph_result_seal.json").unlink()
    GraphReports(cfg, args).seal(package)
    assert asyncio.run(cli.execute(args)) == 0
    summary = reporting.read_json(host / "joint_report.json")
    assert summary["groups"]["all"]["effective_error_cells"] == 2
    assert summary["native_string"]["n_native_cells"] == 1
    assert all(item["evaluated"]["cell"] == 1 for item in summary["historical"].values())
    assert reporting.read_json(host / "error_metrics/goldv29.json")["injected"]["total"] == 1


def test_reference_columns_file_cannot_drop_an_eligible_cell(fixture):
    cfg, args, _ = fixture
    filtered = args.test_raw.parent / "modification_log_reference_columns.csv"
    filtered.write_text(filtered.read_text().splitlines()[0] + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="参考列日志"):
        GraphReports(cfg, args)
