"""Performance-only post-Val workflow. All inputs and API responses are synthetic."""
import asyncio
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from types import SimpleNamespace
import zipfile

import pytest

from workflow import graph_optimization as opt
from workflow.graph_frozen import freeze_pipeline
from workflow.graph_prefix import find_sites, materialize
from workflow.graph_replay import tree_sha256
from workflow.graph_script_export import export_winner


HELPER = """
def evidence(rows):
    buckets = {}
    for i, row in enumerate(rows):
        buckets.setdefault(row, []).append(i + 1)
    result = []
    for n, row in enumerate(rows):
        peers = [p for p in buckets.get(row, ()) if p != n + 1][:2]
        others = [p for p in buckets.get(row, []) if p != n + 1]
        if others:
            result.append((peers, others[0]))
    return result
"""


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data, default=str))


def read(path):
    return json.loads(path.read_bytes())


def code(root, helper=HELPER):
    write(root / "graph_submission.json", {
        "schema_version": 2, "code_files": ["repair.py", "helper.py", "convert.py"],
        "repair": {"argv": ["python", "repair.py", "{raw_root}", "--predictions", "{predictions}", "{output_dir}"]},
        "convert": {"argv": ["python", "convert.py", "{raw_root}", "{output_dir}"]}})
    write(root / "helper.py", helper)
    write(root / "repair.py", """
from helper import evidence
from pathlib import Path
import os, sys, shutil
raw, out = map(Path, sys.argv[1:])
shutil.copytree(raw, out)
rows = (raw / 'a.csv').read_text().splitlines()[1:]
Path(os.environ['GRAPH_REVIEW_PATH']).write_text(repr(evidence(rows)))
""")
    write(root / "convert.py", "import shutil, sys\nshutil.copytree(*sys.argv[1:])\n")
    return root


def test_pure_prefix_preserves_evidence_and_unrelated_code(tmp_path):
    original = code(tmp_path / "original")
    dest = tmp_path / "modified"
    sha = tree_sha256(original)
    sites = find_sites(original)
    assert [s.count for s in sites] == [2, 1]
    assert materialize(original, sha, dest, [1, 2]) != sha == tree_sha256(original)
    for file in ("graph_submission.json", "repair.py", "convert.py"):
        assert (original / file).read_bytes() == (dest / file).read_bytes()
    # Only execute this test's own literal synthetic fixture.
    module = {}
    exec((dest / "helper.py").read_text(), module)
    old = {}
    exec(HELPER, old)
    for rows in ([], ["x"], ["x", "x"], ["x", "x", "y", "y", "x"], ["v"] * 300):
        assert module["evidence"](rows) == old["evidence"](rows)


@pytest.mark.parametrize("amend", [
    lambda x: x.replace("p != n + 1", "p > n + 1"),
    lambda x: x.replace("p != n + 1", "p != n + 1 and check(p)"),
    lambda x: x.replace(".append(i + 1)", ".append(str(i))"),
    lambda x: x.replace("return result", "return result, buckets"),
    lambda x: x.replace("enumerate(rows)", "custom(rows)"),
    lambda x: x.replace("[:2]", "[::2]").replace("others[0]", "len(others)"),
    lambda x: x.replace("[:2]", "[:3]").replace("if others:", "if any(others):"),
    lambda x: x.replace("return result", "return locals()"),
])
def test_sensitive_or_unknown_consumers_are_never_rewritten(tmp_path, amend):
    assert not find_sites(code(tmp_path / "source", amend(HELPER)))


@pytest.fixture
def winner(tmp_path, monkeypatch):
    src, model, host = code(tmp_path / "code"), tmp_path / "model", tmp_path / "val/host"
    inputs = {s: tmp_path / s / "raw" for s in opt.SPLITS}
    for split, raw in inputs.items():
        write(raw / "a.csv", "x\n" + ("a\n" if split == "train" else "b\n") * 3800)
        for part in ("result", "repaired"):
            shutil.copytree(raw, host / "final_replay" / split / part)
    for name in ("weights.pt", "relation_embeddings.npy"):
        write(model / name, "synthetic")
    write(model / "model_manifest.json", {"threshold": .5, "files": {}})
    loader = SimpleNamespace(load_model_bundle=lambda path: (read(path / "model_manifest.json"), None))
    monkeypatch.setitem(sys.modules, "graph.cell_runtime", loader)
    frozen = freeze_pipeline(code_dir=src, model_bundle=model, output_dir=host / "reproducible_snapshot")
    evaluation = tmp_path / "evaluation.json"
    write(evaluation, {"files": {"a.csv": {"key_columns": ["x"]}}})
    write(host / "run_manifest.json", dict(mode="graph_adaptive_val",
          train_raw_sha256=tree_sha256(inputs["train"]), validation_raw_sha256=tree_sha256(inputs["validation"]),
          evaluation_manifest_sha256=hashlib.sha256(evaluation.read_bytes()).hexdigest(),
          configuration=dict(experiment_dir=host.parent, evaluation_manifest=evaluation, **frozen["inference_config"])))
    report = dict(frozen, status="SUCCESS_REPRODUCIBLE", standalone_identical=True,
                  reproducible_snapshot=frozen["frozen_package"], best_score=.9, reproducible_score=.9)
    write(host / "run_report.json", report)
    return dict(host=host, inputs=inputs, winner=report, timeout=90)


async def choose(candidates, usage):
    assert len(candidates) == 2 and "helper.py" not in str(candidates) and "buckets" not in str(candidates)
    return [1, 2]


@pytest.mark.parametrize("enabled,success", [(True, True), (False, True), (True, False)])
def test_runner_hook_only_after_success_and_worker_cleanup(winner, monkeypatch, enabled, success):
    from agent.graph_val_runner import GraphValidationRunner
    order = []
    host, inputs = winner["host"], winner["inputs"]
    cfg = SimpleNamespace(experiment_dir=host.parent, optimize_standalone=enabled,
                          train_raw=inputs["train"], validation_raw=inputs["validation"], replay_timeout_seconds=30)

    async def start():
        order.append("start")

    async def close():
        order.append("close")

    async def freeze(reason):
        order.append("freeze")
        return winner["winner"] if success else {"status": "FAILED"}

    async def optimize(**kw):
        order.append("optimize")
        assert kw["inputs"] == inputs and kw["host"] == host
        return {"status": "ORIGINAL", "reason": "agent_skipped"}

    runner = GraphValidationRunner(cfg, worker=SimpleNamespace(start=start, close=close), backend=object())
    runner.initial = object()
    monkeypatch.setattr(runner, "_prepare", lambda prompt: None)
    monkeypatch.setattr(runner.selection, "stop", lambda cfg: "patience")
    monkeypatch.setattr(runner, "_freeze", freeze)
    monkeypatch.setattr(opt, "optimize_standalone", optimize)
    result = asyncio.run(runner.run("development"))
    assert order == ["start", "freeze", "close"] + (["optimize"] if enabled and success else [])
    if enabled and success:
        assert read(host / "run_report.json")["script_optimization"] == result["script_optimization"]


def test_no_candidate_no_api_and_pending_cannot_export(winner, tmp_path, monkeypatch):
    host = winner["host"]
    monkeypatch.setattr(opt, "find_sites", lambda source: [])
    result = asyncio.run(opt.optimize_standalone(**winner, choose=choose))
    assert result["reason"] == "no_safe_sites" and result["model_turns"] == 0
    write(host / "run_report.json", dict(winner["winner"], script_optimization={"status": "PENDING"}))
    with pytest.raises(ValueError, match="not finalized"):
        export_winner(host.parent, tmp_path / "premature")


def test_small_gains_require_independent_scale_evidence_for_all_limits():
    report = dict(paired_seconds=dict(original=[10, 10, 50], candidate=[9.9, 9.9, 9.9]),
                  edits=[{"limit": 1}, {"limit": 2}])
    assert opt._gain_basis(report) is None
    report["synthetic_lookup_speedup"] = {"1": 12}
    assert opt._gain_basis(report) is None
    report["synthetic_lookup_speedup"]["2"] = 9
    assert opt._gain_basis(report) is None
    report["synthetic_lookup_speedup"]["2"] = 14
    assert opt._gain_basis(report) == "synthetic_lookup_and_faster_replay"
    report["paired_seconds"]["candidate"] = [9, 12, 11]
    assert opt._gain_basis(report) is None
    assert opt._large_group(1) > 0
    with pytest.raises(ValueError):
        opt._large_group(4)


def test_agent_scope_one_no_tool_turn(monkeypatch):
    from agent import pipeline_optimizer as agent
    from agentscope.credential import OpenAICredential
    from agentscope.formatter import OpenAIChatFormatter
    from agentscope.message import TextBlock
    from agentscope.model import ChatResponse
    from lib.agent_runtime import ManagedOpenAIChatModel
    model = ManagedOpenAIChatModel(credential=OpenAICredential(api_key="offline", base_url="https://example.invalid/v1"),
        model="offline", context_size=512000, formatter=OpenAIChatFormatter(), stream=False, max_retries=0)
    calls = []

    async def local_api(model_name, *, messages, **kwargs):
        calls.append(messages)
        assert not kwargs.get("tools")
        return ChatResponse(content=[TextBlock(text='{"sites":[1]}')], is_last=True)

    monkeypatch.setattr(model, "_call_api", local_api)
    monkeypatch.setattr(agent, "make_model", lambda: model)
    assert asyncio.run(agent.choose_sites([dict(id=1)], {})) == [1]
    assert len(calls) == 1


@pytest.mark.parametrize("bad", [[], [True], [3], [1, 1], ["__import__('os')"], None])
def test_no_unapproved_edits_or_model_failure(winner, bad):
    async def invalid(*args):
        if bad is None:
            raise TimeoutError("sensitive api message")
        return bad
    report = asyncio.run(opt.optimize_standalone(**winner, choose=invalid))
    assert report["status"] == "ORIGINAL" and report["source_sha256"] == report["selected_sha256"]
    assert "sensitive" not in str(report) and not (winner["host"] / "optimized_pipeline").exists()


@pytest.mark.parametrize("part", ["result", "repaired", "reviews", "slow", "timeout"])
def test_reject_drift_and_timing_regression(winner, monkeypatch, part):
    async def replay(code, raw, root, timeout):
        new = "optimize-" in str(code.parent)
        if part == "timeout":
            raise TimeoutError()
        values = dict(result=opt._tables(raw), repaired=opt._tables(raw), reviews="a" * 64)
        if new and part != "slow" and raw == winner["inputs"]["validation"]:
            values[part] = "different"
        return (1 if new and part != "slow" else 2), values
    monkeypatch.setattr(opt, "_replay", replay)
    report = asyncio.run(opt.optimize_standalone(**winner, choose=choose))
    assert report["status"] == "ORIGINAL"
    if part == "slow":
        assert report["reason"] == "insufficient_speedup"
    elif part == "timeout":
        assert report["error_type"] == "TimeoutError"
    else:
        assert report["changed"] == [part] and report["split"] == "validation"
    assert not list(winner["host"].glob("optimize-*"))
    assert not (winner["host"] / "optimized_pipeline").exists()


def test_skip_after_reservation_or_when_inputs_change(winner, tmp_path):
    host = winner["host"]
    write(winner["inputs"]["train"] / "a.csv", "changed")
    assert asyncio.run(opt.optimize_standalone(**winner, choose=choose))["model_turns"] == 0
    write(host / "test_reservation.json", {})
    assert asyncio.run(opt.optimize_standalone(**winner, choose=choose))["reason"] == "ineligible"
    with pytest.raises(ValueError, match="reservation"):
        export_winner(host.parent, tmp_path / "package")


@pytest.mark.skipif(not ((sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file()) or
                         (sys.platform == "linux" and Path("/usr/bin/bwrap").is_file())), reason="needs offline sandbox")
def test_paired_sandbox_replays_and_actual_script_export(winner, tmp_path):
    host = winner["host"]
    original = winner["winner"]["code_sha256"]
    default = export_winner(host.parent, tmp_path / "original_script")
    assert default["selected"] == original
    report = asyncio.run(opt.optimize_standalone(**winner, choose=choose))
    print("synthetic replay", report)
    assert report["status"] == "ADOPTED" and report["speedup"] > 1
    assert tree_sha256(host / "reproducible_snapshot/pipeline") == original
    assert len(report["paired_seconds"]["original"]) == 3
    write(host / "run_report.json", dict(winner["winner"], script_optimization=report))
    package = tmp_path / "standalone"
    selected = export_winner(host.parent, package)
    assert selected["original"] == original and selected["selected"] == tree_sha256(package / "steps") != original
    assert selected["test_executions"] == 0 and not (host / "test_reservation.json").exists()
    assert not (package / "model").exists()
    out = tmp_path / "only_train"
    subprocess.run([sys.executable, "-B", str(package / "standalone.py"), "--raw",
                    winner["inputs"]["train"], "--output", out], check=True, timeout=30)
    with zipfile.ZipFile(out / "script_reviews.zip") as z:
        assert hashlib.sha256(z.read("reviews.csv")).hexdigest() == report["equivalence"]["train"]["reviews"]
    assert opt._tables(out) == report["equivalence"]["train"]["result"]
    write(host / "optimized_pipeline/helper.py", "changed")
    with pytest.raises(ValueError, match="changed"):
        export_winner(host.parent, tmp_path / "tampered")
    assert not (tmp_path / "tampered").exists()
