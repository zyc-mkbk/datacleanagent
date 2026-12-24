"""Cross-release contracts. No model calls or Test inputs are needed."""
import asyncio
from dataclasses import replace
from hashlib import sha256
from pathlib import Path
import sys

import pytest

from agent.graph_val_runner import GraphValConfig, RGCNBackend
from benchmarks.profiles import PROFILES
from graph.profiles import Cohort, GRAPH_PROFILES, graph_profile
from scoring.final_truth import ICU_OUTPUTS, N18_OUTPUTS, OUTPUTS
from scoring.score_joint_cells import _read_keys
from workflow import graph_optimization as opt, graph_script_preflight as handoff
from test_graph_optimization import choose, read, winner, write


@pytest.mark.parametrize("tier", ["1p6", "4p7"])
@pytest.mark.parametrize("name,key,outputs,count", [
    ("k29", "hadm_id", OUTPUTS, 28),
    ("icu5000", "stay_id", ICU_OUTPUTS, 28),
    ("n18", "subject_id", N18_OUTPUTS, 34),
    ("i48", "subject_id", ICU_OUTPUTS, 27),
])
def test_profile_matches_manifest_and_final_mapping(name, key, outputs, count, tier, tmp_path):
    profile = f"{name}-{tier}"
    cohort = graph_profile(profile)
    spec = PROFILES[profile]
    manifest = Path(__file__).resolve().parents[1] / "evaluation_manifests" / spec["evaluation_manifest"]
    assert sha256(manifest.read_bytes()).hexdigest() == spec["evaluation_manifest_sha256"]
    tables = read(manifest)["files"]
    assert {value + ".csv" for value in outputs.values()} | {"cohort.csv"} == set(tables)
    assert (cohort.targets, cohort.raw_tables, cohort.split_key) == (len(tables), count, key)
    write(tmp_path / "keys.csv", f"{key}\n1\n2\n")
    assert _read_keys(tmp_path, cohort.split_key) == {"1", "2"}


@pytest.mark.parametrize("profile", ["n18-4p7", "i48-1p6"])
def test_parallel_routing_and_cache_isolation(tmp_path, monkeypatch, profile):
    from graph import parallel_adaptation, parallel_detection

    paths = ("project_root experiment_dir train_raw train_reference validation_raw validation_gold "
             "evaluation_manifest model_bundle source_graph_dir source_supervision_dir source_embedding_dir "
             "embedding_model_dir graph_cache_dir").split()
    cfg = GraphValConfig(**{k: tmp_path / k for k in paths}, benchmark_profile=profile, device="cuda",
                         inference_workers=14, adaptation_workers=4)
    backend = RGCNBackend(cfg)
    serial = RGCNBackend(replace(cfg, inference_workers=0, adaptation_workers=0))
    assert backend.target_cache.feature_code == serial.target_cache.feature_code
    assert backend.target_cache.detector_code != serial.target_cache.detector_code
    assert cfg.optimize_standalone is True
    assert parallel_detection.WORKERS == cfg.inference_workers
    assert parallel_detection.BATCH == cfg.batch_size == 64
    assert parallel_adaptation.WORKERS == cfg.adaptation_workers
    monkeypatch.setattr(backend.cache, "detect", lambda function, **kw: function)
    assert backend.detect(cfg.train_raw, cfg.model_bundle, tmp_path) is parallel_detection.run_detection
    monkeypatch.setattr(parallel_adaptation, "run_adaptation", lambda **kw: kw)
    got = backend.adapt(cfg.model_bundle, cfg.train_raw, tmp_path, tmp_path, tmp_path, expected_views={})
    assert got["target_cache"] is backend.target_cache and got["batch_size"] == 64
    for override in (dict(batch_size=128), dict(adaptation_workers=5), dict(device="cpu"),
                     dict(inference_workers=0), dict(benchmark_profile="icu5000-4p7"),
                     dict(graph_cache_dir=None), dict(adaptation_enabled=False)):
        with pytest.raises(ValueError):
            RGCNBackend(replace(cfg, **override))
    with pytest.raises(ValueError, match="unknown graph"):
        graph_profile("i48-unknown")


@pytest.mark.skipif(not ((sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()) or
                         (sys.platform == "linux" and Path("/usr/bin/bwrap").is_file())), reason="needs offline sandbox")
@pytest.mark.parametrize("optimized", [False, True])
def test_preflight_uses_frozen_script_without_reserving_test(winner, tmp_path, monkeypatch, optimized):
    host = winner["host"]
    inputs = winner["inputs"]
    monkeypatch.setitem(GRAPH_PROFILES, "tiny", Cohort("Tiny", "id", 1, 1))
    manifest = read(host / "run_manifest.json")
    manifest["error_metrics_scope"] = "final"
    reference = tmp_path / "train/reference"
    write(reference / "a.csv", (inputs["train"] / "a.csv").read_text())
    manifest["configuration"].update(
        train_raw=inputs["train"], validation_raw=inputs["validation"], benchmark_profile="tiny",
        validation_clean_split=tmp_path / "clean/val", train_reference=reference)
    write(host / "run_manifest.json", manifest)
    report = dict(winner["winner"], selected_code_round=4)
    if optimized:
        result = asyncio.run(opt.optimize_standalone(**winner, choose=choose))
        assert result["status"] == "ADOPTED"
        report["script_optimization"] = result
    write(host / "run_report.json", report)
    for name in ("train", "val"):
        write(host / f"final_replay/{name}_score.json", {"metrics": {"composite_score": .9}})

    def fake_final(dirty, clean, *, evidence):
        assert dirty == inputs["validation"].parent and clean == tmp_path / "clean/val"
        assert evidence.is_file()
        return dict(status="PASS", caliber="final", split="validation")

    monkeypatch.setattr(handoff, "score_final", fake_final)
    output = tmp_path / "handoff"
    progress = []
    with pytest.raises(ValueError, match="overlaps"):
        asyncio.run(handoff.preflight_winner(host.parent, inputs["train"] / "bad", progress.append))
    pin = asyncio.run(handoff.preflight_winner(host.parent, output, progress.append))
    assert progress == ["VERIFY_TRAIN", "VERIFY_VALIDATION", "PREFLIGHT"]
    assert not (host / "test_reservation.json").exists()
    assert not (output / "test").exists()
    assert read(output / "preflight/host/run_report.json")["test_execution_count"] == 0
    identity = read(output / "val/host/run_manifest.json")["source_graph_val"]
    assert handoff.verify_preflight(output, pin, identity).is_file()
    selected = read(output / "script/offline.json")["script_code_sha256"]
    assert selected == (result["selected_sha256"] if optimized else report["code_sha256"])
    write(output / "script/steps/helper.py", "changed")
    with pytest.raises(ValueError, match="snapshot changed"):
        handoff.verify_preflight(output, pin, identity)
    write(host / "test_reservation.json", {})
    with pytest.raises(ValueError, match="reserved"):
        asyncio.run(handoff.preflight_winner(host.parent, tmp_path / "again"))
    assert not (tmp_path / "again").exists()
