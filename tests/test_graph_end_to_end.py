"""Offline acceptance of adaptive validation, frozen replay and host-only cell scoring."""
from __future__ import annotations

import asyncio
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

pytestmark = pytest.mark.skipif(
    not ((sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file())
         or (sys.platform == "linux" and Path("/usr/bin/bwrap").is_file())),
    reason="requires the macOS sandbox or Linux bubblewrap",
)


def write_csv(path, columns, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def make_source(tmp):
    """Create a one-layer local Qwen3 and a two-layer strict R-GCN with source supervision."""
    import numpy as np
    import torch
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast, Qwen3Config, Qwen3Model

    from graph.builder import build_graph
    from graph.cell_models import CellRGCN
    from graph.cell_runtime import export_model_bundle
    from graph.embedding import build_embeddings, Qwen3EmbeddingBackend

    qwen = tmp / "encoder"
    vocab = {"[PAD]": 0, "[UNK]": 1, "good": 2, "bad": 3, "value": 4, "table": 5}
    tokenizer = Tokenizer(models.WordLevel(vocab=vocab, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    PreTrainedTokenizerFast(tokenizer_object=tokenizer, unk_token="[UNK]", pad_token="[PAD]",
                            model_max_length=128).save_pretrained(qwen)
    # The production embedding contract requires a 1024-wide output. Keep the
    # attention, feed-forward, vocabulary and depth tiny for this local fixture.
    torch.manual_seed(11)
    encoder = Qwen3Model(Qwen3Config(vocab_size=len(vocab), hidden_size=1024, intermediate_size=16,
                                     num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=1,
                                     head_dim=8, max_position_embeddings=128, pad_token_id=0))
    encoder.save_pretrained(qwen)
    raw, graph, labels, embeddings = (tmp / n for n in ("source_raw", "graph", "labels", "embeddings"))
    write_csv(raw / "table.csv", ["value"], [[x] for x in ["good", "bad"] * 5])
    build_graph(raw, graph)
    backend = Qwen3EmbeddingBackend(str(qwen), device="cpu", max_length=64)
    build_embeddings(graph, embeddings, backend, max_length=64)
    relations = graph / "relation_ids.json"
    labels.mkdir()
    supervision = np.array([0, 1] * 5, dtype=np.int8)
    np.savez_compressed(labels / "supervision_masks.npz", cell_indices=np.arange(10),
                        cell_labels=supervision, cell_source=supervision * 2,
                        cell_folds=np.repeat(np.arange(5, dtype=np.int8), 2))
    (labels / "supervision_manifest.json").write_text(json.dumps({
        "status": "SUCCESS", "training_observation_count": 10, "dirty_training_count": 5,
        "clean_training_count": 5, "relation_ids_sha256": hashlib.sha256(relations.read_bytes()).hexdigest(),
    }))
    model = CellRGCN(1024, 8, len(read_json(relations)), 1, strict_rows=True, layer_count=2,
                     basis_count=2, dropout=0)
    torch.save({"model": model.state_dict(), "validation_threshold": 0.5,
                "config": {"model_type": "strict_rgcn", "rgcn_layers": 2, "hidden_dim": 8,
                           "dropout": 0, "fanouts": [8, 4]}}, tmp / "source.pt")
    export_model_bundle(checkpoint=tmp / "source.pt", graph_dir=graph, embedding_dir=embeddings,
                        output_dir=tmp / "initial_model")
    return dict(model_bundle=tmp / "initial_model", source_graph_dir=graph, source_supervision_dir=labels,
                source_embedding_dir=embeddings, embedding_model_dir=qwen)


class ScriptedWorker:
    """Generate a better second-round rule without consulting host-only references."""

    def __init__(self, workdir):
        self.workdir = workdir
        self.round = 0

    async def start(self):
        pass

    async def close(self):
        pass

    async def run_turn(self, prompt):
        self.round += 1
        repair = dedent("""
            import csv, os, pathlib, sys
            raw, predictions, target = map(pathlib.Path, sys.argv[1:])
            with predictions.open() as stream:
                flags = list(csv.DictReader(stream))
            with (raw / 'table.csv').open() as stream:
                values = list(csv.DictReader(stream))
            assert len(flags) == len(values)
            target.mkdir()
            with (target / 'table.csv').open('w', newline='') as output, open(os.environ['GRAPH_REVIEW_PATH'], 'w', newline='') as review:
                writer, reviews = csv.writer(output), csv.writer(review)
                writer.writerow(['value'])
                reviews.writerow(['table','raw_row_index','column','decision','original_value','repaired_value','repair_confirmed'])
                for index, row in enumerate(values, 1):
                    old = row['value']
                    new = 'fixed' if old == 'bad' else old
                    if HANDLE_PREFIX:
                        new = new.removeprefix('prefix:')
                    changed = old != new
                    writer.writerow([new])
                    reviews.writerow(['table',index,'value','error' if changed else 'clean',old,new,int(changed)])
        """).replace("HANDLE_PREFIX", str(self.round >= 2))
        (self.workdir / "repair.py").write_text(repair, encoding="utf-8")
        (self.workdir / "convert.py").write_text("import shutil, sys\nshutil.copytree(sys.argv[1],sys.argv[2])\n")
        (self.workdir / "graph_submission.json").write_text(json.dumps({
            "schema_version": 2, "code_files": ["repair.py", "convert.py"],
            "repair": {"argv": ["python", "repair.py", "{raw_root}", "{predictions}", "{output_dir}"]},
            "convert": {"argv": ["python", "convert.py", "{raw_root}", "{output_dir}"]},
        }))


def test_local_qwen_two_round_adaptation_preflight_and_one_shot_test(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from agent.graph_val_runner import GraphValConfig, GraphValidationRunner
    from graph.__main__ import execute

    root = Path(__file__).resolve().parents[1]
    dirty, clean = tmp_path / "dirty", tmp_path / "clean"
    for split, values, targets in [
        ("train", ["bad", "good"], ["fixed", "good"]),
        ("validation", ["prefix:green", "good", "bad"], ["green", "good", "fixed"]),
        ("test", ["good", "bad", "prefix:blue"], ["good", "fixed", "blue"]),
    ]:
        write_csv(dirty / split / "raw/table.csv", ["value"], [[v] for v in values])
        write_csv(dirty / split / "reference/table.csv", ["value"], [[v] for v in targets])
        clean_split = clean / ("val" if split == "validation" else split)
        write_csv(clean_split / "raw/table.csv", ["value"], [[v] for v in targets])
        for directory in (dirty / split, clean_split):
            write_csv(directory / "keys.csv", ["hadm_id"], [["synthetic"]])
        write_csv(dirty / split / "modification_log.csv",
                  ["raw_file", "raw_row_index", "column", "clean_value", "dirty_value", "operation"],
                  [["table.csv", index, "value", gold, old, "cell_update"]
                   for index, (old, gold) in enumerate(zip(values, targets)) if old != gold])
    test_split = dirty / "test"
    capacity = dirty / "synthetic_counts.json"
    capacity.write_text(json.dumps({"name": dirty.name, "splits": {"test": {"total_cells": 3, "total_rows": 3}}}))
    manifest = tmp_path / "evaluation_manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "files": {"table.csv": {"key_columns": ["value"]}}}))
    val = tmp_path / "experiment/val"
    config = GraphValConfig(project_root=root, experiment_dir=val, train_raw=dirty / "train/raw",
                            train_reference=dirty / "train/reference", validation_raw=dirty / "validation/raw",
                            validation_gold=dirty / "validation/reference", evaluation_manifest=manifest,
                            max_rounds=2, epochs=1, batch_size=8, **make_source(tmp_path))
    original = (config.model_bundle / "weights.pt").read_bytes()
    worker = ScriptedWorker(val / "agent_workdir")
    monkeypatch.setattr(GraphValidationRunner, "_create_worker", lambda self: worker)
    config_path, prompt_path = tmp_path / "config.json", tmp_path / "prompt.txt"
    config_path.write_text(json.dumps(asdict(config), default=str))
    prompt_path.write_text("Normalize synthetic labels")
    args = SimpleNamespace(config=config_path, prompt_file=prompt_path, stage="run", test_raw=test_split / "raw",
                           test_gold=test_split / "reference", clean_root=clean, capacity_report=capacity,
                           replay_timeout=120, scoring_timeout=120)
    assert asyncio.run(execute(args)) == 0
    report = read_json(val / "host/run_report.json")
    assert report["status"] == "SUCCESS_REPRODUCIBLE" and worker.round == report["rounds"] == 2
    assert report["selected_code_round"] == 2 and report["reproducible_score"] == 1.0
    first, second = [read_json(path) for path in sorted((val / "host/rounds").glob("round_*/round.json"))]
    feedback = sorted((val / "host/public_feedback").glob("round_*.json"))
    assert len(feedback) == 2 and all(read_json(path)["train_passed"] for path in feedback)
    assert second["val_score"] > first["val_score"]
    assert first["model_before_sha256"] != first["model_after_sha256"] == second["model_before_sha256"]
    assert report["model_sha256"] == second["model_before_sha256"]
    assert second["pseudo_label_counts"] == {"raw_error": 2, "raw_clean": 1, "repaired_clean": 2}
    assert (config.model_bundle / "weights.pt").read_bytes() == original
    for directory in ("detection", "train_detection"):
        hit = read_json(val / "host/final_replay" / directory / "detection_report.json")
        assert hit["cache_hit"] and Path(hit["predictions"]).is_file()
    preflight = val.parent / "preflight/host"
    assert read_json(preflight / "preflight_attestation.json")["status"] == "SUCCESS"
    assert read_json(preflight / "test_capacity.json")["total_cells"] == 3
    test_host = val.parent / "test/host"
    run = read_json(test_host / "run_report.json")
    assert run["status"] == "SUCCESS" and run["test_execution_count"] == 1 and run["score"] == 1.0
    scores = read_json(test_host / "test_cell_metrics.json")
    assert scores["model_sha256"] == report["model_sha256"]
    cells = scores["groups"]["all"]
    assert cells["combined"]["tp"] == cells["repair"]["tp"] == 2
    assert cells["combined"]["f1"] == cells["repair"]["f1"] == 1.0
    started = (test_host / "test_started.json").read_bytes()
    args.stage = "test"
    with pytest.raises(ValueError, match="new and empty"):
        asyncio.run(execute(args))
    assert (test_host / "test_started.json").read_bytes() == started
    assert read_json(test_host / "run_report.json")["test_execution_count"] == 1
