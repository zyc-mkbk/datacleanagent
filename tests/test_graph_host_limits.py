"""Host-only graph checks use synthetic inputs only."""
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from workflow.graph_capacity import check_test_capacity
from workflow.graph_val_cache import ValidationDetectionCache


def test_cell_report_records_unavailable_evidence_without_exposing_raw_values(tmp_path, monkeypatch):
    from graph import __main__ as cli

    def invalid(*args, **kwargs):
        raise ValueError("private value")

    monkeypatch.setattr(cli, "score_split", invalid)
    report = tmp_path / "metrics.json"
    evidence = tmp_path / "evidence.csv"
    assert not cli.cell_report(tmp_path / "validation", tmp_path / "clean", evidence, report)
    assert json.loads(report.read_text()) == {
        "status": "FAILED", "error_type": "ValueError", "split": "validation", "evidence": str(evidence)
    }


def test_cache_binds_raw_bundle_encoder_and_inference_settings(tmp_path):
    host = tmp_path / "host"
    host.mkdir()
    raw, model, encoder = (tmp_path / n for n in ("raw", "model", "encoder"))
    for directory in (raw, model, encoder):
        directory.mkdir()
        (directory / "input").write_text("v1")
    calls = []
    def detect(**kwargs):
        output = kwargs["output_dir"]
        output.mkdir()
        calls.append(output)
        path = output / "predictions.csv"
        path.write_text("synthetic")
        return {"status": "SUCCESS", "predictions": str(path)}

    cache = ValidationDetectionCache(host)
    args = dict(raw_dir=raw, model_bundle=model, embedding_model_dir=encoder,
                device="cpu", seed=7, batch_size=16)
    def run(index):
        return cache.detect(detect, output_dir=host / str(index), **args)

    initial, repeat = run(1), run(2)
    assert not initial["cache_hit"] and repeat["cache_hit"] and len(calls) == 1
    assert Path(repeat["predictions"]) == calls[0] / "predictions.csv"
    assert json.loads((host / "2/detection_report.json").read_bytes()) == repeat
    assert not (host / "2/predictions.csv").exists()
    for i, directory in enumerate((raw, model, encoder), 3):
        (directory / "input").write_text("v2")
        assert not run(i)["cache_hit"]
    args["seed"] = 9
    assert not run(6)["cache_hit"]
    assert len(calls) == 5
    (calls[-1] / "predictions.csv").write_text("corrupted")
    with pytest.raises(ValueError, match="digest mismatch"):
        run(7)
    assert not (host / "7").exists()
    with pytest.raises(ValueError, match="private host"):
        cache.detect(detect, output_dir=tmp_path / "agent_workdir", **args)


def test_capacity_checks_destination_volume_using_archived_counts_only(tmp_path, monkeypatch):
    dataset, snapshot = tmp_path / "sample", tmp_path / "frozen"
    dataset.mkdir()
    (snapshot / "model").mkdir(parents=True)
    (snapshot / "model/model_manifest.json").write_text(json.dumps({"architecture": {"input_dim": 1024}}))
    counts = {"name": dataset.name, "splits": {"test": {"total_rows": 2, "total_cells": 8}}}
    manifest = dataset / "v2_rawerror_k29_final_report.json"
    manifest.write_text(json.dumps(counts))
    paths = dict(test_raw=dataset / "test/raw", output_dir=tmp_path / "new/experiment/test",
                 frozen_snapshot=snapshot)
    free = 0
    def disk_usage(path):
        assert path == tmp_path
        return SimpleNamespace(free=free)
    monkeypatch.setattr("workflow.graph_capacity.shutil.disk_usage", disk_usage)
    with pytest.raises(ValueError, match="空间检查未通过"):
        check_test_capacity(**paths)
    assert not paths["test_raw"].exists() and not (tmp_path / "new").exists()
    free = 2 * 1024**3
    result = check_test_capacity(**paths)
    assert result["row_embeddings_bytes"] == 2 * 1024 * 2
    free = result["minimum_required_bytes"]
    assert check_test_capacity(**paths)["high_cardinality_planning_bytes"] > free
    alternate = manifest.rename(dataset / "sizes.json")
    with pytest.raises(ValueError, match="missing trusted"):
        check_test_capacity(**paths)
    assert check_test_capacity(**paths, archive_report=alternate)["source"] == str(alternate)
    counts["name"] = "other-version"
    alternate.write_text(json.dumps(counts))
    with pytest.raises(ValueError, match="different dataset"):
        check_test_capacity(**paths, archive_report=alternate)
