"""Run graph-assisted validation, preflight, and one-shot Test with Data Clean Agent."""
import argparse
import asyncio
import csv
from dataclasses import replace
import json
import os
import sys
import zipfile
from pathlib import Path

from agent.graph_val_cli import load_config
from agent.graph_val_runner import GraphValidationRunner
from agent.harness_sandbox import require_path_isolated, sandbox_visible_recursive_roots
from agent.terminal import run_with_terminal_signals
from agent.test_harness import (
    TestHarness, TestHarnessConfig, TestPreflight, TestPreflightConfig,
    _atomic_json, _run_frozen_replay,
)
from scoring.final import score_final
from scoring.score_joint_cells import score_split


def _offline_graph_sandbox(*, frozen=False):
    if sys.platform == "linux":
        from agent.linux_graph_sandbox import frozen_command, offline_command
        return frozen_command if frozen else offline_command
    return None


async def replay_graph(request):
    """Frozen graph programs receive only the designated raw split."""
    return await _run_frozen_replay(replace(request, train_reference=None), sandbox_prefix=_offline_graph_sandbox(frozen=True))


def cell_report(dirty, clean, evidence, output, final=False):
    try:
        score = score_final if final else score_split
        report = score(dirty, clean, evidence=evidence)
    except (ValueError, KeyError, FileNotFoundError, csv.Error, zipfile.BadZipFile) as exc:
        # The frozen evidence can be scored again without another Test replay.
        report = {"status": "FAILED", "error_type": type(exc).__name__,
                  "split": dirty.name, "evidence": str(evidence)}
    _atomic_json(output, report)
    return report["status"] == "PASS"


async def execute(args):
    if args.stage == "preflight-script":
        from workflow.graph_script_preflight import preflight_winner
        pin = await preflight_winner(args.val_dir, args.output, progress=lambda phase: print(phase, flush=True))
        print(json.dumps({"phase": "preflight-script", "snapshot": pin["snapshot"], "test_executions": 0}))
        return 0
    if args.stage == "export-script":
        from workflow.graph_script_export import export_winner
        report = export_winner(args.val_dir.expanduser(), args.output.expanduser().absolute())
        print(json.dumps(report), flush=True)
        return 0
    cfg = load_config(args.config.expanduser().resolve())
    project = Path(__file__).resolve().parents[1]
    if cfg.project_root != project:
        raise ValueError("graph config must use this Data Clean Agent installation")
    val = cfg.experiment_dir
    run = val.parent
    preflight = run / "preflight"
    test = run / "test"
    # All three stages use distinct, fixed run directories.
    if val in (preflight, test):
        raise ValueError("validation directory overlaps preflight or test")
    if args.stage in ("run", "test") and test.exists() and any(test.iterdir()):
        raise ValueError("experiment directory must be new and empty; use graph rescore for retained results")
    if args.stage in ("run", "test", "rescore"):
        visible = sandbox_visible_recursive_roots(
            cfg.train_raw, cfg.train_reference, cfg.validation_raw, project / "skills",
            val, preflight, test, include_shell_state=True,
        )
        for private in (args.test_raw, args.test_gold, args.clean_root):
            require_path_isolated(private, visible, error_message="private split overlaps development paths")
        require_path_isolated(args.test_gold, (args.test_raw,), error_message="test inputs overlap")
        require_path_isolated(args.clean_root, (args.test_raw,), error_message="cell truth overlaps test data")
    if args.stage in ("run", "validate"):
        if getattr(args, "clean_root", None) is not None:
            clean_val = (args.clean_root / "val").resolve()
            if cfg.validation_clean_split is not None and cfg.validation_clean_split != clean_val:
                raise ValueError("配置与 --clean-root 的验证集原表目录不一致")
            cfg = replace(cfg, validation_clean_split=clean_val)
        prompt = args.prompt_file.read_text(encoding="utf-8")
        result = await GraphValidationRunner(cfg).run(prompt)
        print(json.dumps({"phase": "validation", **result}), flush=True)
        if result["status"] != "SUCCESS_REPRODUCIBLE":
            return 1
    if args.stage in ("preflight", "run"):
        result = await TestPreflight(
            TestPreflightConfig(project, val, preflight, cfg.train_raw, args.replay_timeout),
            replay_runner=replay_graph,
        ).run()
        print(json.dumps({"phase": "preflight", "status": result.status}), flush=True)
        if result.status != "SUCCESS":
            return 1
    if args.stage not in ("run", "test", "rescore"):
        return 0
    reports = None
    origin = json.loads((val / "host/run_manifest.json").read_text(encoding="utf-8"))
    profile = origin.get("configuration", {}).get("benchmark_profile", "")
    if profile != cfg.benchmark_profile:
        raise ValueError("配置中的 benchmark_profile 与本次 Val 不一致")
    if profile or args.stage == "rescore":
        from scoring.graph_reporting import GraphReports
        reports = GraphReports(cfg, args)

    harness = TestHarness(
        TestHarnessConfig(project, val, preflight / "host/preflight_attestation.json", test,
                          args.test_raw, args.test_gold, cfg.evaluation_manifest,
                          getattr(args, "replay_timeout", 1800), args.scoring_timeout),
        replay_runner=replay_graph, score_sandbox_prefix=_offline_graph_sandbox(),
    )
    metrics = {}
    if args.stage != "rescore":
        from workflow.graph_capacity import check_test_capacity
        capacity = check_test_capacity(test_raw=args.test_raw, output_dir=test,
                                       frozen_snapshot=val / "host/reproducible_snapshot",
                                       archive_report=args.capacity_report)
        _atomic_json(preflight / "host/test_capacity.json", capacity)
        replay = val / "host" / "final_replay"
        for directory, raw, clean in (("train", cfg.train_raw, "train"), ("validation", cfg.validation_raw, "val")):
            metrics[directory] = cell_report(
                raw.parent, args.clean_root / clean, replay / directory / "review/combined_predictions.csv",
                val / "host" / f"{directory}_cell_metrics.json", bool(reports and reports.final))
        if reports and not all(metrics.values()):
            print(json.dumps({"phase": "cell_metrics", "passed": metrics, "test_execution_count": 0}), flush=True)
            return 1
        if reports:
            score_runner = harness.score_runner

            async def sealed_score(package, gold, manifest, timeout):
                # The harness has already checked the frozen replay and its archive.
                reports.seal(package)
                return await score_runner(package, gold, manifest, timeout)

            harness.score_runner = sealed_score
        result = await harness.run()
        print(json.dumps({"phase": "test", "status": result.status, "composite_score": result.score,
                          "test_execution_count": result.test_execution_count}), flush=True)
        if result.status != "SUCCESS":
            return 1
    if reports:
        summary = await reports.score(harness)
        metrics["test"] = summary["status"] == "PASS"
        print(json.dumps({"phase": "joint_report", "composite": summary["composite"],
                          "error_metrics_scope": summary.get("error_metrics_scope", "historical"),
                          "errors": summary.get("final"), "historical": list(summary.get("historical", {}))}), flush=True)
    else:
        metrics["test"] = cell_report(args.test_raw.parent, args.clean_root / "test",
                                     result.result_package / "graph_detection.zip", test / "host/test_cell_metrics.json")
    print(json.dumps({"phase": "cell_metrics", "passed": metrics}), flush=True)
    return 0 if all(metrics.values()) else 1


def main():
    parser = argparse.ArgumentParser(prog="dataclean graph", description="R-GCN 图检测与 Agent 联合清洗")
    stages = parser.add_subparsers(dest="stage", required=True)
    for command, help_text in (
        ("export-script", "导出已核验的离线脚本，不启动 Test"),
        ("preflight-script", "复核冻结脚本在 Train 和 Val 的输出并生成预检凭据，不启动 Test"),
    ):
        stage = stages.add_parser(command, help=help_text)
        stage.add_argument("--val-dir", type=Path, required=True)
        stage.add_argument("--output", type=Path, required=True)
    for name in ("validate", "preflight", "test", "run", "rescore"):
        stage = stages.add_parser(name)
        stage.add_argument("--config", type=Path, required=True)
        if name != "preflight":
            stage.add_argument("--prompt-file", type=Path, required=name != "test",
                               help="本次 Val 使用的提示词，正式图评分必须提供")
        if name == "validate":
            stage.add_argument("--clean-root", type=Path, help="可选的宿主干净源表根目录，验证只使用 val 子目录")
        if name in ("preflight", "test", "run"):
            stage.add_argument("--replay-timeout", type=float, default=1800)
        if name in ("test", "run", "rescore"):
            stage.add_argument("--test-raw", type=Path, required=True)
            stage.add_argument("--test-gold", type=Path, required=True)
            stage.add_argument("--clean-root", type=Path, required=True,
                               help="宿主独占的干净源表根目录，含 train、val、test")
            if name != "rescore":
                stage.add_argument("--capacity-report", type=Path,
                                   help="可选的同数据集宿主清单，含 Test 行数与格数")
            stage.add_argument("--scoring-timeout", type=float, default=3600)
    args = parser.parse_args()
    os.umask(0o077)
    status, received = asyncio.run(run_with_terminal_signals(execute(args)))
    return 128 + int(received) if received else status


if __name__ == "__main__":
    raise SystemExit(main())
