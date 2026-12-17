"""Exercise real offline repair and conversion. All records are fictional."""

import asyncio
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from textwrap import dedent

import pytest

from agent.graph_val_runner import GraphValidationRunner
from workflow.graph_diagnostics import diagnose
from workflow.graph_replay import tree_sha256

pytestmark = pytest.mark.skipif(
    not (
        (sys.platform == "darwin" and Path("/usr/bin/sandbox-exec").is_file())
        or (sys.platform == "linux" and Path("/usr/bin/bwrap").is_file())
    ),
    reason="needs offline sandbox",
)


@pytest.mark.parametrize(
    "mode,effect",
    [
        ("ignore", "NO_OBSERVED_CHANGE"),
        ("review", "REVIEW_ONLY"),
        ("repair", "REPAIR_CHANGED"),
        ("unstable", None),
    ],
)
def test_frozen_code_contrast(tmp_path, mode, effect):
    code, raw, gold = (tmp_path / d for d in ("code", "raw", "expected"))
    for folder in (code, raw, gold):
        folder.mkdir()
    (raw / "t.csv").write_text("value\nbad\n")
    (gold / "t.csv").write_text("value\ngood\n")
    preds = tmp_path / "original.csv"
    preds.write_text("table,raw_row_index,column,dirty_score,threshold,prediction\nt,1,value,0.2,0.5,0\n")
    (code / "graph_submission.json").write_text(
        json.dumps(
            {
                "schema_version": 2,
                "code_files": ["repair.py", "convert.py"],
                "repair": {"argv": ["python", "repair.py", "{raw_root}", "{predictions}", "{output_dir}"]},
                "convert": {"argv": ["python", "convert.py", "{raw_root}", "{predictions}", "{output_dir}"]},
            }
        )
    )
    (code / "repair.py").write_text(
        "mode="
        + repr(mode)
        + "\n"
        + dedent("""
        import csv, os, sys
        from pathlib import Path
        raw, predictions, output = map(Path, sys.argv[1:])
        with predictions.open() as stream:
            alarm = next(csv.DictReader(stream))["prediction"] == "1"
        old = (raw/"t.csv").read_text().splitlines()[1]
        change = mode == "repair" and alarm and old == "bad"
        new = "good" if change else old
        output.mkdir()
        (output/"t.csv").write_text("value\\n"+new+"\\n")
        with open(os.environ["GRAPH_REVIEW_PATH"],"w",newline="") as stream:
            w = csv.writer(stream)
            w.writerow("table,raw_row_index,column,decision,original_value,repaired_value,repair_confirmed,review_version,rule_id,trigger,basis,check_result,sources,repair_sources".split(","))
            if alarm and mode != "ignore":
                w.writerow(["t",1,"value","error" if change else "uncertain",old,new,int(change),2,"test","alarm",
                    "violation" if change else "unknown","check","[]","[]"])
    """)
    )
    (code / "convert.py").write_text(
        dedent("""
        import csv, shutil, sys
        with open(sys.argv[2]) as f:
            assert next(csv.DictReader(f))["dirty_score"] == "0.2"
        shutil.copytree(sys.argv[1],sys.argv[3])
    """)
    )
    cfg = SimpleNamespace(experiment_dir=tmp_path / "host", validation_gold=gold, replay_timeout_seconds=30)
    worker = GraphValidationRunner(cfg, backend=object())
    worker.val_keys = {"t.csv": ("value",)}
    worker._inputs = {raw: tree_sha256(raw)}
    base = tmp_path / "base"
    score = asyncio.run(worker._diagnostic_replay(code, raw, preds, preds, base))
    if mode == "unstable":
        (base / "result/t.csv").write_text("value\nunexpected\n")
    before = (tree_sha256(code), tree_sha256(base), preds.read_bytes(), tree_sha256(raw))
    report = asyncio.run(
        diagnose(
            root=tmp_path / "diag",
            code=code,
            code_hash=before[0],
            raw=raw,
            predictions=preds,
            baseline=base,
            score=score,
            seed=666,
            replay=worker._diagnostic_replay,
        )
    )
    assert before == (tree_sha256(code), tree_sha256(base), preds.read_bytes(), tree_sha256(raw))
    assert worker.selection.rounds == 0 and not worker._candidates
    if mode == "unstable":
        assert report["status"] == "UNSTABLE_CONTROL" and list(report["runs"]) == ["repeat"]
        return
    assert report["status"] == "COMPLETE", report
    assert report["runs"]["same_side"]["effect"] == "NO_OBSERVED_CHANGE"
    delta = report["runs"]["cross_threshold"]
    assert delta["effect"] == effect
    assert bool(delta["changed_tables"]) == (mode == "repair")
    assert "bad" not in json.dumps(report) and "good" not in json.dumps(report)
