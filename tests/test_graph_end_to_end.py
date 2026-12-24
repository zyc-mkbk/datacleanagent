"""Offline acceptance of adaptive validation, frozen replay and host-only cell scoring."""
from __future__ import annotations

import asyncio
import csv
from dataclasses import asdict, replace
import hashlib
import json
import os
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


def make_source(tmp, schema=None, *, threshold=0.5):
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
    for table, headers in (schema or {"table.csv": ["value"]}).items():
        write_csv(raw / table, headers, [[x] * len(headers) for x in ["good", "bad"] * 5])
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
    model = CellRGCN(1024, 8, len(read_json(relations)), len(schema or {"table"}), strict_rows=True, layer_count=2,
                     basis_count=2, dropout=0)
    torch.save({"model": model.state_dict(), "validation_threshold": threshold,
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
        self.prompts = []

    async def start(self):
        pass

    async def close(self):
        pass

    async def run_turn(self, prompt):
        self.round += 1
        self.prompts.append(prompt)
        repair = dedent("""
            import csv, os, pathlib, sys
            raw, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[-1])
            assert len(sys.argv) == 3 or (len(sys.argv) == 5 and sys.argv[2] == "--predictions")
            predictions = pathlib.Path(sys.argv[3]) if len(sys.argv) == 5 else None
            if predictions:
                with predictions.open() as stream:
                    flags = list(csv.DictReader(stream))
            with (raw / 'table.csv').open() as stream:
                values = list(csv.DictReader(stream))
            assert not predictions or len(flags) == len(values)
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
            "repair": {"argv": ["python", "repair.py", "{raw_root}", "--predictions", "{predictions}", "{output_dir}"]},
            "convert": {"argv": ["python", "convert.py", "{raw_root}", "{output_dir}"]},
        }))


def test_unverified_reviews_do_not_train_preflight_and_one_shot_test(tmp_path, monkeypatch):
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
    check = read_json(val / "host/standalone_check.json")
    assert report["standalone_check"] == check["status"] == "PASS"
    assert check["selected_code_round"] == 2 and check["code_sha256"] == report["code_sha256"]
    assert check["repair_argv"] == ["python", "repair.py", "{raw_root}", "{output_dir}"]
    assert check["result"] == {"total": 1, "identical": 1, "changed": []}
    assert not list((val / "host/rounds").rglob("standalone*"))
    first, second = [read_json(path) for path in sorted((val / "host/rounds").glob("round_*/round.json"))]
    feedback = sorted((val / "host/public_feedback").glob("round_*.json"))
    assert len(feedback) == 2 and all(read_json(path)["train_passed"] for path in feedback)
    early, final = map(read_json, feedback)
    assert json.loads(worker.prompts[0].split("Feedback:\n")[-1]) == {}
    assert json.loads(worker.prompts[1].split("Feedback:\n")[-1]) == early
    # A scored, structurally valid submission can still need a different conversion rule.
    assert all("pipeline_notes.md" in prompt and "convert.py" in prompt for prompt in worker.prompts)
    summary = (val / "host/rounds/round_0001/round_summary.md").read_text().strip()
    assert summary in worker.prompts[1].split("Feedback:\n")[0]
    assert "table.csv" in summary and "键" in summary and "Train" in summary
    assert "无对照" in summary
    assert final["progress"] == second["progress"]
    assert first["notes_status"] == second["notes_status"] == "MISSING"
    assert final["progress"]["score_delta"] == .3
    assert final["progress"]["changes"]["repair_script"]
    assert not final["progress"]["changes"]["convert_script"]
    assert final["progress"]["changes"]["targets"] == {"changed": 1, "total": 1}
    assert all(str(clean) not in prompt and "modification_log.csv" not in prompt for prompt in worker.prompts)
    assert early["error_detection"] == early["error_repair"] == dict(precision=1., recall=0.5, f1=0.667)
    assert final["error_detection"] == final["error_repair"] == dict(precision=1., recall=1., f1=1.)
    assert len(final["score_components"]) == 4 and set(final["score_components"].values()) == {1.}
    assert final["score_components"] == final["files"][0]["score_components"]
    assert second["val_score"] > first["val_score"]
    assert first["model_before_sha256"] == first["model_after_sha256"] == second["model_before_sha256"]
    assert report["model_sha256"] == second["model_before_sha256"]
    assert second["pseudo_label_counts"] == {"raw_error": 0, "raw_clean": 0, "repaired_clean": 0}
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


def test_feedback_can_drive_a_conversion_only_fix_without_new_graph_alarms(tmp_path):
    """Only synthetic inputs, no online provider or Test. Train and Val keys differ."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from agent.graph_val_runner import GraphValConfig, GraphValidationRunner

    class ConversionWorker(ScriptedWorker):
        async def run_turn(self, prompt):
            if not self.prompts:
                await super().run_turn(prompt)
                (self.workdir / "pipeline_notes.md").write_text("检查转换时是否去掉统一前缀。")
                return
            self.prompts.append(prompt)
            assert "键匹配 0/1" in prompt and "转换" in prompt
            assert "prefix:green" not in prompt
            assert (self.workdir / "pipeline_notes.md").is_file()
            (self.workdir / "convert.py").write_text(dedent("""
                import csv, pathlib, sys
                raw, target = map(pathlib.Path, sys.argv[1:])
                target.mkdir()
                with (raw / "table.csv").open() as f, (target / "table.csv").open("w", newline="") as out:
                    writer = csv.writer(out)
                    writer.writerow(["value"])
                    for row in csv.DictReader(f):
                        writer.writerow([row["value"].removeprefix("prefix:")])
            """))

    for split, value in (("train", "blue"), ("validation", "green")):
        write_csv(tmp_path / split / "raw/table.csv", ["value"], [["prefix:" + value]])
        write_csv(tmp_path / split / "reference/table.csv", ["value"], [[value]])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "files": {"table.csv": {"key_columns": ["value"]}}}))
    val = tmp_path / "val"
    config = GraphValConfig(project_root=Path(__file__).resolve().parents[1], experiment_dir=val,
        train_raw=tmp_path / "train/raw", train_reference=tmp_path / "train/reference",
        validation_raw=tmp_path / "validation/raw", validation_gold=tmp_path / "validation/reference",
        evaluation_manifest=manifest, max_rounds=2, adaptation_enabled=False, **make_source(tmp_path))
    worker = ConversionWorker(val / "agent_workdir")
    report = asyncio.run(GraphValidationRunner(config, worker=worker).run("Normalize labels using Train examples"))
    assert report["selected_code_round"] == 2 and report["best_score"] == 1
    progress = read_json(val / "host/public_feedback/round_0002.json")["progress"]
    assert progress["score_delta"] == .9
    assert progress["changes"] == dict(repair_script=False, convert_script=True, weights=False, other_files=False,
                                       repaired=dict(changed=0, total=1), targets=dict(changed=1, total=1))
    assert not list((val / "host/reproducible_snapshot").rglob("pipeline_notes.md"))
    assert not (val / "host/rounds/round_0002/code/pipeline_notes.md").exists()
    records = [read_json(path) for path in sorted((val / "host/rounds").glob("*/round.json"))]
    assert [r["notes_status"] for r in records] == ["UPDATED", "UNCHANGED"]
    assert "检查转换时是否去掉统一前缀" not in worker.prompts[1]


class TwelveTableWorker(ScriptedWorker):
    """Use a different proposed repair on each submission, with no private input."""
    async def run_turn(self, prompt):
        await super().run_turn(prompt)
        train = self.workdir / "inputs/train/predictions.csv"
        val = self.workdir / "inputs/validation/predictions.csv"
        assert train.read_bytes() != val.read_bytes()
        assert "train_self_check()" in prompt and "inputs/validation/predictions.csv" in prompt
        assert not (self.workdir / "inputs/predictions.csv").exists()
        assert "alarm_changes.csv" in prompt and "--predictions optional" in prompt
        for predictions in (train, val):
            changes = predictions.with_name("alarm_changes.csv")
            assert changes.read_text().startswith("table,raw_row_index,column,change")
            changes.write_text("changed by worker")
        train.write_text("changed by worker")
        val.write_text("changed by worker")
        repair = dedent("""
            import csv, json, os, pathlib, shutil, sys
            raw, target = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[-1])
            assert len(sys.argv) == 3 or (len(sys.argv) == 5 and sys.argv[2] == "--predictions")
            predictions = pathlib.Path(sys.argv[3]) if len(sys.argv) == 5 else None
            if predictions:
                with predictions.open() as f:
                    flags = list(csv.DictReader(f))
            shutil.copytree(raw, target)
            with (raw / "icu/chartevents.csv").open() as f:
                values = list(csv.DictReader(f))
            if predictions:
                assert sum(p["table"] == "icu/chartevents" and p["column"] == "charttime" for p in flags) == len(values)
            with (raw / "hosp/admissions.csv").open() as f:
                admissions = {r["hadm_id"]: r["subject_id"] for r in csv.DictReader(f)}
            with (raw / "icu/icustays.csv").open() as f:
                stays = {r["stay_id"]: (r["hadm_id"],r["subject_id"]) for r in csv.DictReader(f)}
            with open(os.environ["GRAPH_REVIEW_PATH"], "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["table","raw_row_index","column","decision","original_value","repaired_value","repair_confirmed",
                                 "review_version","rule_id","trigger","basis","check_result","sources","repair_sources"])
                for index, row in enumerate(values, 1):
                    owner = admissions[row["hadm_id"]]
                    assert stays[row["stay_id"]] == (row["hadm_id"], owner)
                    refs = json.dumps([["hosp/admissions",index,"subject_id"],
                                       ["icu/icustays",index,"subject_id"]])
                    old = row["subject_id"]
                    writer.writerow(["icu/chartevents",index,"subject_id","error" if owner != old else "clean",
                                     old,owner,int(owner != old),2,"owner","rule","mismatch" if owner!=old else "match",
                                     "unique patient link",refs,refs if owner!=old else "[]"])
                    row["subject_id"] = owner
                    value = row["charttime"]
                    if index <= LIMIT:
                        writer.writerow(["icu/chartevents",index,"charttime","error",value,value,0,
                                         2,"calendar","rule","violation","invalid day","[]","[]"])
                    else:
                        writer.writerow(["icu/chartevents",index,"charttime","uncertain",value,value,0,
                                         2,"calendar","rule","unknown","no reliable date","[]","[]"])
            with (target / "icu/chartevents.csv").open("w", newline="") as f:
                rows = csv.DictWriter(f, list(values[0]))
                rows.writeheader()
                rows.writerows(values)
        """).replace("LIMIT", str(min(self.round, 2)))
        (self.workdir / "repair.py").write_text(repair)
        converter = dedent("""
            import csv, json, pathlib, sys
            raw, target = map(pathlib.Path, sys.argv[1:])
            columns = json.loads(pathlib.Path("columns.json").read_text())
            renames = {"admissions.csv":"hosp/admissions.csv", "demographics.csv":"hosp/patients.csv",
                       "diagnoses.csv":"hosp/diagnoses_icd.csv"}
            for name, header in columns.items():
                if name == "admissions.csv" and MODE == "missing":
                    continue
                path = target / name
                path.parent.mkdir(exist_ok=True, parents=True)
                with path.open("w", newline="") as f:
                    writer = csv.writer(f)
                    writer.writerow(header[::-1] if name == "admissions.csv" and MODE == "order" else header)
                    with (raw / renames.get(name, name)).open() as src:
                        rows = csv.reader(src)
                        next(rows)
                        writer.writerows(rows)
        """)
        submission = self.workdir / "graph_submission.json"
        data = read_json(submission)
        data["code_files"].append("columns.json")
        submission.write_text(json.dumps(data))
        (self.workdir / "columns.json").write_text(json.dumps(self.columns))
        script = self.workdir / "convert.py"
        if self.round == 1:
            for mode in ("missing", "order", "content"):
                script.write_text(converter.replace("MODE", repr(mode)))
                feedback = await self.runner._self_check()
                assert "validation" not in json.dumps(feedback)
                assert "error_detection" not in feedback and "error_repair" not in feedback
                assert feedback["train_passed"] == (mode == "content"), feedback
                assert self.runner.selection.rounds == self.runner.selection.stale == 0
            assert feedback["train_score"] < 1 and len(feedback["files"]) == 12
            assert not list(self.runner.host.glob("rounds/*/validation"))
        script.write_text(converter.replace("MODE", repr("submit")))
        return {"tool_calls": 3 if self.round == 1 else 0}


@pytest.mark.parametrize("tier", ["k29-1p6", "k29-4p7"])
def test_twelve_tables_real_two_fits_from_seed_and_selfcheck(tmp_path, monkeypatch, tier):
    import zipfile
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from agent.graph_val_runner import GraphValConfig, GraphValidationRunner
    from graph.__main__ import execute
    root = Path(__file__).resolve().parents[1]
    manifest = root / "evaluation_manifests/k29_gastritis_duodenitis_v3_1.json"
    columns = {name: [*info["key_columns"], "detail"] for name, info in read_json(manifest)["files"].items()}
    columns["admissions.csv"].append("subject_id")
    columns["icu/icustays.csv"].extend(["subject_id", "hadm_id"])
    from benchmarks.profiles import PROFILES, digest
    profile = dict(PROFILES[tier], keys_sha256={})
    monkeypatch.setitem(PROFILES, tier, profile)
    dirty, clean = tmp_path / "dirty", tmp_path / "clean"
    names = {"admissions.csv": "hosp/admissions.csv", "diagnoses.csv": "hosp/diagnoses_icd.csv",
             "demographics.csv": "hosp/patients.csv"}
    schema = {names.get(name, name): header for name, header in columns.items()}
    for split, count in (("train", 2), ("validation", 3), ("test", 4)):
        values = [f"202{index}-02-31 00:00:00" for index in range(count)]
        other = clean / ("val" if split == "validation" else split)
        for folder in (dirty / split, other):
            write_csv(folder / "keys.csv", ["hadm_id"], [[str(count)]])
        profile["keys_sha256"][split] = digest(dirty / split / "keys.csv")
        location = dict(raw_file="icu/chartevents.csv", raw_row_index=0, column="valuenum", source_error_id="demo")
        native = dict(**location, split=split, raw_dirty_value="700", repaired_value="120",
                      detection_mode="T2_impossible", also_had_injection="yes")
        write_csv(dirty / split / "mimic_native_error_log.csv", list(native), [list(native.values())])
        for name, header in columns.items():
            filename = names.get(name, name)
            rows = [[v if k == "charttime" else str(i) for k in header] for i, v in enumerate(values, 1)]
            if name == "icu/chartevents.csv":
                rows[0][header.index("subject_id")] = "9"
                rows[0][header.index("valuenum")] = "700"
            write_csv(dirty / split / "raw" / filename, header, rows)
            if name == "icu/chartevents.csv":
                rows[0][header.index("subject_id")] = "1"
                rows[0][header.index("valuenum")] = "100"
            write_csv(other / "raw" / filename, header, rows)
            if name == "admissions.csv":
                rows[0][-1] = "synthetic-residual"
            if name == "icu/chartevents.csv":
                rows[0][header.index("valuenum")] = "120"
            write_csv(dirty / split / "reference" / name, header, rows)
    capacity = dirty / profile["dataset_manifest"]
    counts = {"total_cells": 4 * sum(map(len, schema.values())), "total_rows": 4 * len(schema)}
    capacity.write_text(json.dumps({"name": dirty.name, "splits": {"test": counts}}))
    profile["dataset_manifest_sha256"] = digest(capacity)
    val = tmp_path / "experiment/val"
    config = GraphValConfig(project_root=root, experiment_dir=val, train_raw=dirty / "train/raw",
        train_reference=dirty / "train/reference", validation_raw=dirty / "validation/raw",
        validation_gold=dirty / "validation/reference", evaluation_manifest=manifest,
        max_rounds=3, batch_size=8, benchmark_profile=tier,
        graph_cache_dir=tmp_path / "shared", device=os.environ.get("DCA_SYNTHETIC_DEVICE", "cpu"),
        # Keep the tiny model's anchors unflagged for the deterministic training fixture.
        # Double-alarm adjudication is exercised in test_graph_traces.
        **make_source(tmp_path, schema, threshold=0.999))
    seed = hashlib.sha256((config.model_bundle / "weights.pt").read_bytes()).hexdigest()
    def scripted(runner):
        worker = TwelveTableWorker(runner.workdir)
        worker.runner, worker.columns = runner, columns
        return worker
    monkeypatch.setattr(GraphValidationRunner, "_create_worker", scripted)
    config_path, prompt = tmp_path / "config.json", tmp_path / "prompt.txt"
    config_path.write_text(json.dumps(asdict(config), default=str))
    prompt.write_text("Only synthetic rows")
    args = SimpleNamespace(config=config_path, prompt_file=prompt, stage="run", test_raw=dirty / "test/raw",
        test_gold=dirty / "test/reference", clean_root=clean, capacity_report=capacity,
        replay_timeout=120, scoring_timeout=120)
    assert asyncio.run(execute(args)) == 0
    rounds = sorted((val / "host/rounds").glob("round_*"))
    records = [read_json(path / "round.json") for path in rounds]
    for path, record in zip(rounds, records):
        cells = read_json(path / "feedback_cell_metrics.json")
        assert cells["status"] == "PASS" and cells["caliber"] == "final"
        public = read_json(val / "host/public_feedback" / (path.name + ".json"))
        assert public["error_metrics_scope"] == "final"
        for key in ("detection", "repair"):
            assert public["error_" + key]["f1"] == round(cells["groups"]["all"][key]["f1"], 3)
        assert cells["evidence_sha256"] == hashlib.sha256(Path(record["combined_predictions"]).read_bytes()).hexdigest()
        assert list(path.rglob("feedback_cell_metrics.json")) == [path / "feedback_cell_metrics.json"]
    assert [r["self_checks"] for r in records] == [3, 0, 0]
    assert [r["stale"] for r in records] == [0, 1, 2]
    assert [r["progress"]["previous_round"] for r in records] == [None, 1, 2]
    assert records[1]["progress"]["changes"]["repair_script"]
    assert records[1]["progress"]["changes"]["targets"] == {"changed": 0, "total": 12}
    assert records[2]["progress"]["table_counts"] == {"improved": 0, "declined": 0, "unchanged": 12}
    assert [r["pseudo_count"] for r in records] == [5, 6, 6]
    assert records[1]["pseudo_label_counts"] == {"raw_error": 3, "raw_clean": 2, "repaired_clean": 1}
    assert records[0]["code_sha256"] != read_json(rounds[0] / "self_checks/check_0003.json")["code_sha256"]
    assert records[0]["evidence_digest"] != records[1]["evidence_digest"] == records[2]["evidence_digest"]
    assert records[2]["adaptation_status"] in {"UNCHANGED", "REUSED"}
    assert not (rounds[2] / "adapted_model").exists()
    for path, record in zip(rounds[:2], records):
        assert record["adaptation_status"] == "SUCCESS", record
        fit = read_json(path / "adapted_model/adaptation_report.json")
        assert record["fit_executed"] and record["weights_changed_from_initial"]
        assert record["optimizer_steps"] == fit["optimizer_steps"]
        assert record["model_comparison"]["effect"] == "NO_OBSERVED_CHANGE"
        assert fit["parent_model_sha256"] == seed != fit["model_sha256"]
        assert fit["verified_views"]["repaired"] and fit["verified_views"]["raw"] != fit["verified_views"]["repaired"]
        assert fit["optimizer_steps"] > 0 and len(fit["losses"]) == 2
        assert all(0 <= v < float("inf") for v in fit["losses"])
        for split in ("detection", "train_detection"):
            candidate = read_json(path / "candidate" / split / "detection_report.json")
            assert candidate["model_sha256"] == fit["model_sha256"]
            assert candidate["feature_cache_hit"] and not candidate["prediction_cache_hit"]
        assert read_json(path / "adapted_model/raw/feature_source.json")["cache_hit"]
    assert not read_json(rounds[0] / "adapted_model/feature_source.json")["cache_hit"]
    assert read_json(rounds[1] / "adapted_model/feature_source.json")["cache_hit"]
    assert hashlib.sha256((config.model_bundle / "weights.pt").read_bytes()).hexdigest() == seed
    final = read_json(val / "host/run_report.json")
    diag = read_json(val / "host/diagnostics/report.json")
    assert diag["status"] == final["diagnosis"] == "COMPLETE", diag
    assert set(diag["runs"]) == {"repeat", "same_side", "cross_threshold"}
    assert diag["runs"]["cross_threshold"]["effect"] == "NO_OBSERVED_CHANGE"
    assert not list((val / "host/diagnostics").glob("*.csv"))
    assert len(list((val / "host/evidence").glob("round_*.json"))) == 3
    assert final["model_sha256"] == seed and final["selected_code_round"] == 1
    check = read_json(val / "host/standalone_check.json")
    assert check["status"] == "PASS" and check["identical"] and final["standalone_identical"]
    assert check["result"] == {"total": 12, "identical": 12, "changed": []}
    assert check["code_sha256"] == records[0]["code_sha256"] != records[1]["code_sha256"]
    assert [r["input_alarm_changes"]["validation"]["has_previous"] for r in records] == [False, True, True]
    assert final["reproducible_score"] == final["best_score"] < 1
    test = val.parent / "test/host"
    assert read_json(test / "run_report.json")["test_execution_count"] == 1
    summary = read_json(test / "joint_report.json")
    assert summary["error_metrics_scope"] == "final" and summary["test_execution_count"] == 1
    assert summary["final"] == read_json(test / "error_metrics/final.json")["groups"]["all"]
    assert "historical" not in summary and not (test / ".graph_indexes").exists()
    assert "final" in (test / "joint_report.md").read_text()
    args.stage = "rescore"
    assert asyncio.run(execute(args)) == 0
    assert read_json(test / "joint_report.json") == summary
    assert read_json(test / "run_report.json")["test_execution_count"] == 1
    package = test / "test_result_package"
    assert {p.relative_to(package).as_posix() for p in package.rglob("*.csv")} == set(columns)
    with zipfile.ZipFile(package / "graph_detection.zip") as archive:
        assert {"combined_predictions.csv", "summary.json"} <= set(archive.namelist())

    # Simulate a new experiment: neither the encoder nor the detector can run.
    from agent.graph_val_runner import RGCNBackend
    def unexpected(*args, **kwargs):
        raise AssertionError("unexpected recomputation")
    monkeypatch.setattr("graph.cell_runtime.run_detection", unexpected)
    monkeypatch.setattr("workflow.graph_target_cache.build_target_features", unexpected)
    repeat = replace(config, experiment_dir=tmp_path / "repeat")
    host = repeat.experiment_dir / "host"
    backend = RGCNBackend(repeat)
    for split, raw in (("train", config.train_raw), ("validation", config.validation_raw)):
        result = backend.detect(raw, config.model_bundle, host / split)
        assert result["feature_cache_hit"] and result["prediction_cache_hit"]
        assert Path(result["predictions"]).parent == host / split
    cache = backend.target_cache
    with pytest.raises(ValueError, match="wrong raw split"):
        cache.features(config.train_raw, config.model_bundle, "validation")
    with pytest.raises(ValueError, match="overlaps"):
        RGCNBackend(replace(config, graph_cache_dir=config.train_raw / "cache"))
    # A changed input must miss, and a failed builder must leave no new entry.
    extra = config.train_raw / "new.csv"
    extra.write_text("id\n1\n")
    with pytest.raises(AssertionError, match="unexpected recomputation"):
        RGCNBackend(repeat).detect(config.train_raw, config.model_bundle, host / "changed")
    assert len(list((cache.root / "train/features").glob("*/cache_manifest.json"))) == 1
    assert not list((cache.root / "train/features").glob(".building-*"))
    for layer, key, filename in (("predictions", "prediction_key", "predictions.csv"),
                                 ("features", "feature_key", "value_embeddings.npy")):
        item = config.graph_cache_dir / "validation" / layer / result[key] / filename
        item.write_bytes(b"corrupted")
        with pytest.raises(ValueError, match="checksum mismatch"):
            RGCNBackend(repeat).detect(config.validation_raw, config.model_bundle, host / layer)


@pytest.mark.skipif(os.environ.get("DCA_LIVE_SANDBOX_TEST") != "1",
                    reason="requires a local loopback model and real sandboxed AgentScope Worker")
def test_fixed_graph_worker_selfcheck_then_changed_submission(tmp_path, monkeypatch):
    import shlex
    import threading
    from test_benchmark_end_to_end import loopback_model
    from agent.graph_val_runner import GraphValConfig, GraphValidationRunner
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    root = Path(__file__).resolve().parents[1]
    for split in ("train", "validation"):
        write_csv(tmp_path / split / "raw/table.csv", ["value"], [["bad"]])
        write_csv(tmp_path / split / "reference/table.csv", ["value"], [["fixed"]])
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps({"schema_version": 1, "files": {"table.csv": {"key_columns": ["value"]}}}))
    val = tmp_path / "val"
    cfg = GraphValConfig(project_root=root, experiment_dir=val, train_raw=tmp_path / "train/raw",
        train_reference=tmp_path / "train/reference", validation_raw=tmp_path / "validation/raw",
        validation_gold=tmp_path / "validation/reference", evaluation_manifest=manifest,
        max_rounds=2, patience=1, max_iters=10, adaptation_enabled=False, **make_source(tmp_path))
    draft = tmp_path / "synthetic-program"
    draft.mkdir()
    asyncio.run(ScriptedWorker(draft).run_turn("synthetic"))
    def write(path):
        return "printf '%s' " + shlex.quote(path.read_text()) + " > " + shlex.quote(path.name)
    create = "set -eu\ntest -s inputs/train/predictions.csv\ntest -s inputs/validation/predictions.csv\n"
    create += "\n".join(write(f) for f in sorted(draft.iterdir()))
    steps = [("Bash", {"command": create}), ("train_self_check", {}),
             ("Bash", {"command": "printf 'raise ValueError()' > convert.py"}), None,
             ("Bash", {"command": write(draft / "convert.py")}), ("train_self_check", {})]
    requests = []
    with loopback_model("", requests, steps=steps) as server:
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            monkeypatch.setenv("DCA_CUSTOM_MODEL", "1")
            monkeypatch.setenv("DCA_SKIP_LOCAL_MODEL_CONFIG", "1")
            monkeypatch.setenv("OPENAI_API_KEYS_JSON", '["fixture-only"]')
            monkeypatch.setenv("MODEL_NAME", "fixture-model")
            monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{server.server_port}/v1")
            result = asyncio.run(GraphValidationRunner(cfg).run("Synthetic example only"))
        finally:
            server.shutdown()
            thread.join(timeout=3)
    assert len(requests) == 7
    assert result["rounds"] == result["selected_code_round"] == 2
    assert result["best_score"] == 1
    assert str(cfg.validation_gold) not in json.dumps(requests)
    first, second = [read_json(p) for p in sorted((val / "host/rounds").glob("*/round.json"))]
    assert first["pipeline_status"] == "INVALID" and first["stale"] == 0
    assert "未评分" in (val / "host/rounds/round_0001/round_summary.md").read_text()
    assert second["progress"]["previous_round"] is None
    assert second["adaptation_status"] == "DISABLED"
    for r in [first, second]:
        assert r["self_checks"] == 1 and r["agent"]["completed_tools"]["train_self_check"] == 1
        assert read_json(val / f"host/rounds/round_{r['round']:04d}/self_checks/check_0001.json")["result"]["train_passed"]
