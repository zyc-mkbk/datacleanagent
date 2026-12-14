"""Exercise the production benchmark CLI against two tiny datasets and a loopback model."""
import csv
import hashlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import threading

import pytest


pytestmark = pytest.mark.skipif(os.environ.get("DCA_LIVE_SANDBOX_TEST") != "1",
                                reason="需要 macOS sandbox-exec 和本机回环服务")
PROJECT = Path(__file__).resolve().parents[1]
# Three source table names differ from the final package in the synthetic MIMIC fixture.
RAW_NAMES = {"admissions.csv": "hosp/admissions.csv", "demographics.csv": "hosp/patients.csv",
             "diagnoses.csv": "hosp/diagnoses_icd.csv"}
PIPELINE = """import csv, sys
from pathlib import Path
raw, output = map(Path, sys.argv[1:])
renames = {'hosp/admissions.csv': 'admissions.csv', 'hosp/patients.csv': 'demographics.csv',
           'hosp/diagnoses_icd.csv': 'diagnoses.csv'}
for src in raw.rglob('*.csv'):
    relative = src.relative_to(raw).as_posix()
    dest = output / renames.get(relative, relative)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with src.open(newline='') as source, dest.open('w', newline='') as target:
        rows = csv.DictReader(source)
        writer = csv.DictWriter(target, fieldnames=rows.fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: value.removesuffix('?') for key, value in row.items()})
"""


def dump(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False), encoding="utf-8")


def table(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as out:
        writer = csv.DictWriter(out, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fixture(root, name):
    """Pin only the generated input hashes in an isolated copy of the launch config."""
    project = root / "project"
    project.mkdir()
    for folder in ("agent", "lib", "workflow", "scoring", "skills", "evaluation_manifests", "benchmarks"):
        shutil.copytree(PROJECT / folder, project / folder, ignore=shutil.ignore_patterns("__pycache__"))
    for file in ("dataclean", "config_loader.py", "model_config.yaml"):
        shutil.copy2(PROJECT / file, project / file)
    profiles_file = project / "benchmarks/profiles.json"
    profiles = json.loads(profiles_file.read_text())
    spec = profiles[name]
    # Historical prompts contain private examples and are absent from Git.
    # Never copy them into a loopback fixture, even in an authorized checkout.
    prompt = project / "prompts" / spec["prompt"]
    prompt.parent.mkdir()
    prompt.write_text("按训练示例处理合成表格。保留原始文件。", encoding="utf-8")
    spec["prompt_sha256"] = sha(prompt)
    data_root = root / "datasets"
    dataset = data_root / spec["dataset"]
    dataset.mkdir(parents=True)
    index = dataset / spec["dataset_manifest"]
    dump(index, {"fixture": name})
    spec["dataset_manifest_sha256"] = sha(index)
    mimic = spec["family"] == "mimic"
    view = data_root / spec["view"]
    output_tables = json.loads((project / "evaluation_manifests" / spec["evaluation_manifest"]).read_text())["files"]
    for ordinal, split in enumerate(("train", "validation", "test"), 1):
        if split == "test":
            folder = dataset / ("test" if mimic else "correction")
        else:
            folder = dataset / split
        ref_name = "reference"
        if not mimic and split != "train":
            ref_name = "gold" if split == "validation" else "reference_private"
        for name_out, configuration in output_tables.items():
            clean = {col: str(ordinal) for col in configuration["key_columns"]}
            error_col = "valuenum" if name_out == "icu/chartevents.csv" else "fixture_code"
            clean[error_col] = str(10 + ordinal)
            dirty = dict(clean)
            if not mimic or name_out == "icu/chartevents.csv":
                dirty[error_col] += "?"
            table(folder / ref_name / name_out, clean)
            table(folder / "raw" / RAW_NAMES.get(name_out, name_out), dirty)
            if split == "test" and name_out == "icu/chartevents.csv":
                log = dict(raw_file=name_out, raw_row_index=0, operation="cell_update",
                           column=error_col, clean_value=clean[error_col], dirty_value=dirty[error_col],
                           error_subtype="mimic_native_synthetic")
                table(folder / "modification_log.csv", log)
                table(folder / "mimic_native_error_log.csv",
                      {**clean, "raw_row_index": 0, "mimic_native_value": dirty[error_col],
                       "repaired_value": clean[error_col]})
            if split == "test" and not mimic:
                diff = dataset / "host_private/cell_diff.jsonl"
                diff.parent.mkdir()
                dump(diff, dict(index=str(ordinal), column=error_col, clean_value=clean[error_col],
                                dirty_value=dirty[error_col], split="correction"))
        keys = folder / "keys.csv"
        table(keys, {"hadm_id" if mimic else "index": str(ordinal)})
        spec["keys_sha256"][split] = sha(keys)
    dump(profiles_file, profiles)
    return project, data_root, view / "validation/raw"


def loopback_model(command, requests, *, steps=None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(req)
            actions = steps or [("Skill", {"skill": "correction_intra_table_errors"}), ("Bash", {"command": command})]
            if self.path != "/v1/chat/completions" or req["model"] != "fixture-model" or len(requests) > len(actions) + 1:
                self.send_error(400)
                return
            delta = {"role": "assistant"}
            done = "stop"
            if len(requests) <= len(actions) and actions[len(requests)-1]:
                tool, args = actions[len(requests)-1]
                delta["tool_calls"] = [{"index": 0, "id": f"call-{len(requests)}", "type": "function",
                                        "function": {"name": tool, "arguments": json.dumps(args)}}]
                done = "tool_calls"
            else:
                delta["content"] = "合成验证结果已交付。"
            frames = []
            for block, reason in ((delta, None), ({}, done)):
                event = {"id": "chat-synthetic", "model": "fixture-model", "created": 1,
                         "object": "chat.completion.chunk",
                         "choices": [{"index": 0, "delta": block, "finish_reason": reason}]}
                frames.append("data: " + json.dumps(event))
            body = ("\n\n".join([*frames, "data: [DONE]"]) + "\n\n").encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
    return ThreadingHTTPServer(("127.0.0.1", 0), Handler)


@pytest.mark.parametrize("profile", ["k29-1p6", "hospital-correction"])
def test_benchmark_from_cli_through_error_scores(tmp_path, profile):
    project, data_root, val_raw = fixture(tmp_path.resolve(), profile)
    submission = {"schema_version": 1, "result_root": "result",
                  "replay": {"argv": ["python", "{workdir}/clean.py", "{raw_root}", "{output_dir}"]}}
    command = "\n".join(["set -eu", "cat > clean.py <<'PY_CODE'", PIPELINE, "PY_CODE",
                         "echo " + shlex.quote(json.dumps(submission)) + " > submission.json",
                         "echo '{}' > train_analysis.json", "python clean.py " + shlex.quote(str(val_raw)) + " result"])
    requests = []
    runs = tmp_path / "runs"
    with loopback_model(command, requests) as model:
        thread = threading.Thread(target=model.serve_forever, daemon=True)
        thread.start()
        env = {key: os.environ[key] for key in ("HOME", "PATH", "TMPDIR", "LANG") if key in os.environ}
        env.update(PYTHONDONTWRITEBYTECODE="1", DCA_CUSTOM_MODEL="1", DCA_SKIP_LOCAL_MODEL_CONFIG="1",
                   OPENAI_API_KEYS_JSON='["fixture-only"]', MODEL_NAME="fixture-model",
                   OPENAI_API_BASE=f"http://127.0.0.1:{model.server_port}/v1")
        cli = [sys.executable, str(project / "dataclean"), "benchmark"]
        args = [profile, "--datasets-root", str(data_root)]
        try:
            actions = [["check", *args], ["run", *args, "--runs-dir", str(runs), "--suffix", "synthetic"]]
            if profile == "k29-1p6":
                actions.insert(0, ["prepare-view", *args])
            for action in actions:
                outcome = subprocess.run([*cli, *action], env=env, cwd=project, capture_output=True,
                                         text=True, timeout=65)
                assert outcome.returncode == 0, (outcome.stdout[-1500:], outcome.stderr[-1500:])
        finally:
            model.shutdown()
            thread.join(timeout=3)
    assert len(requests) == 3
    last_messages = json.dumps(requests[-1]["messages"], ensure_ascii=False)
    assert "证据要求" in last_messages
    assert str(val_raw.parent / "gold") not in last_messages
    assert str(val_raw.parent / "reference") not in last_messages
    run = runs / profile / "synthetic"
    combined = json.loads(next(run.rglob("full_experiment_report.json")).read_text())
    assert combined["test_execution_count"] == combined["scoring_execution_count"] == 1
    assert combined["validation"]["best_score"] == combined["validation"]["reproducible_score"] == 1
    assert combined["test"]["score"] == 1
    val_report = json.loads((run / "validation/host/run_report.json").read_text())
    usage = val_report["validation_usage"]
    assert usage["skills_read"] == {"correction_intra_table_errors": 1}
    assert usage["completed_tools"]["Bash"] == usage["completed_tools"]["Skill"] == 1
    metrics = run / "test/host/error_metrics"
    expected = ("goldv29", "v29", "str", "oldsw", "old", "goldstr", "goldold") if profile == "k29-1p6" else ("correction",)
    for caliber in expected:
        detail = json.loads((metrics / (caliber + ".json")).read_text())
        assert detail["detection"]["F1"] == detail["repair"]["F1"] == 1
    if profile == "k29-1p6":
        native = json.loads((metrics / "native_string.json").read_text())
        assert native["n_native_cells"] == native["repair_rate"] == 1
