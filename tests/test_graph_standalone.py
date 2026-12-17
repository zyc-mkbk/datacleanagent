"""Independent Val replay on synthetic inputs, without starting a model or Test."""
import asyncio
import hashlib
import json
from pathlib import Path
import sys
from textwrap import dedent
from types import SimpleNamespace

import pytest

from agent.graph_val_runner import GraphValidationRunner
from workflow.graph_replay import tree_sha256
from workflow.graph_selection import Combination, Detector
from workflow.graph_standalone import check_standalone, standalone_argv


@pytest.mark.parametrize("arg", [("--predictions", "{predictions}"), ("--predictions={predictions}",),
                                 ("{predictions}",), ()])
def test_omit_only_prediction_argument(arg):
    prefix = ("python", "repair.py", "--raw", "{raw_root}")
    suffix = ("--rules", "my_rules.json", "--output", "{output_dir}")
    assert standalone_argv(prefix + arg + suffix) == prefix + suffix


@pytest.mark.parametrize("arg", ["--predictions", "cached/{predictions}", "--other={predictions}"])
def test_ambiguous_prediction_argument(arg):
    with pytest.raises(ValueError):
        standalone_argv(("python", "repair.py", "{raw_root}", arg, "{output_dir}"))


@pytest.mark.skipif(not ((sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file())
                         or (sys.platform == "linux" and Path("/usr/bin/bwrap").is_file())),
                    reason="requires offline sandbox")
@pytest.mark.parametrize("case,stage", [
    ("identical", "complete"), ("different", "complete"), ("dependent", "repair"),
    ("missing", "target_tables"), ("bad_schema", "target_tables"), ("wrong_rows", "repaired_tables"),
])
def test_independent_val_replay(tmp_path, case, stage):
    raw, code, baseline = tmp_path / "validation/raw", tmp_path / "code", tmp_path / "final/validation"
    for directory in (raw, code, baseline / "repaired", baseline / "result"):
        directory.mkdir(parents=True)
    (raw / "table.csv").write_text("value\nold\n")
    for part in ("repaired", "result"):
        (baseline / part / "table.csv").write_text("value\nfixed\n")
    (code / "graph_submission.json").write_text(json.dumps({
        "schema_version": 2, "code_files": ["repair.py", "convert.py"],
        "repair": {"argv": ["python", "repair.py", "{raw_root}", "--predictions", "{predictions}", "{output_dir}"]},
        "convert": {"argv": ["python", "convert.py", "{raw_root}", "{output_dir}"]},
    }))
    (code / "repair.py").write_text("case = " + repr(case) + "\n" + dedent("""
        import os, sys
        from pathlib import Path
        raw, repaired = map(Path, sys.argv[1:])
        assert (raw / "table.csv").is_file() and not Path("inputs").exists()
        if case == "dependent":
            raise RuntimeError("private error from script")
        repaired.mkdir()
        result = "fixed" if case != "different" else "other"
        if case == "wrong_rows":
            result += "\\nextra"
        (repaired / "table.csv").write_text("value\\n" + result + "\\n")
        Path(os.environ["GRAPH_REVIEW_PATH"]).write_text("table,raw_row_index,column,decision,original_value,repaired_value,repair_confirmed\\n"
                                                        "table,1,value,error,old," + result + ",1\\n")
    """))
    (code / "convert.py").write_text("case = " + repr(case) + "\n" + dedent("""
        import sys
        from pathlib import Path
        src, dst = map(Path, sys.argv[1:])
        dst.mkdir()
        if case != "missing":
            content = (src / "table.csv").read_text()
            (dst / "table.csv").write_text(content if case != "bad_schema" else "new_header\\nfixed\\n")
    """))
    check = asyncio.run(check_standalone(code=code, code_hash=tree_sha256(code), raw=raw,
                        raw_hash=tree_sha256(raw), baseline=baseline, timeout=30))
    assert check["stage"] == stage
    assert check["status"] == ("PASS" if stage == "complete" else "FAILED")
    if stage == "complete":
        assert check["identical"] == (case == "identical")
        assert check["result"]["changed"] == ([] if case == "identical" else ["table.csv"])
    assert "private error" not in json.dumps(check) and not list(baseline.parent.glob("standalone-*"))


def test_failed_standalone_check_never_reselects_or_freezes(tmp_path, monkeypatch):
    raw, code, model = (tmp_path / n for n in ("raw", "code", "model"))
    for path in (raw, code, model):
        path.mkdir()
    (model / "weights.pt").write_bytes(b"seed")
    cfg = SimpleNamespace(experiment_dir=tmp_path / "val", validation_raw=raw, replay_timeout_seconds=10)
    runner = GraphValidationRunner(cfg, backend=object())
    runner._inputs = {raw: tree_sha256(raw)}
    detector = Detector(model, hashlib.sha256(b"seed").hexdigest())
    pair = Combination(1, detector, code, tree_sha256(code), .9, tmp_path / "predictions.csv")
    runner.selection.submit(pair)
    calls = []

    async def evaluate(*args):
        return SimpleNamespace(pair=pair)

    async def fail(**kwargs):
        calls.append(kwargs["code_hash"])
        return {"status": "FAILED", "stage": "repair", "error_type": "RuntimeError"}

    monkeypatch.setattr(runner, "_evaluate", evaluate)
    monkeypatch.setattr("agent.graph_val_runner.check_standalone", fail)
    report = asyncio.run(runner._freeze("patience"))
    assert report["status"] == "STANDALONE_CHECK_FAILED" and report["failed_stage"] == "repair"
    assert runner.selection.best == pair and not runner.selection.disqualified
    assert calls == [pair.code_hash] and (runner.host / "standalone_check.json").is_file()
    assert not (runner.host / "reproducible_snapshot").exists()
