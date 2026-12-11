"""Command-line entry point for the twelve reproducibility benchmarks."""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from .profiles import PROJECT, PROFILES, Inputs, prepare_view
from .reporting import score


def parser():
    cli = argparse.ArgumentParser(description="Data Clean Agent 实验基准")
    sub = cli.add_subparsers(required=True, dest="command")
    sub.add_parser("list", aliases=["profiles"], help="列出已冻结的实验配置")
    for name in ("check", "prepare-view", "run", "score"):
        cmd = sub.add_parser(name, help={
            "check": "本地检查配置和输入文件", "prepare-view": "从原始切分建立独立开发视图",
            "run": "运行验证迭代及冻结测试", "score": "计算冻结测试的错误级指标",
        }[name])
        cmd.add_argument("profile", choices=[*PROFILES, *(["all"] if name == "check" else [])])
        cmd.add_argument("--datasets-root", type=Path, required=True, help="外置数据集公共根目录")
        if name in ("run", "check"):
            cmd.add_argument("--view", type=Path, help="指定当前配置的外部 train/validation 视图")
            cmd.add_argument("--composite-only", action="store_true", help="仅运行宿主综合评分")
        if name == "prepare-view":
            cmd.add_argument("--dest", type=Path, help="视图目标（默认历史相对路径）")
        if name == "run":
            cmd.add_argument("--runs-dir", default=Path("runs"), type=Path)
            cmd.add_argument("--suffix", default=None, help="独立运行标识，缺省使用当前时间")
        if name == "score":
            cmd.add_argument("--run-dir", required=True, type=Path, help="本次运行的 validation/test 共同父目录")
    return cli


def run(inputs: Inputs, args) -> int:
    issues = inputs.issues(error_scores=not args.composite_only)
    if issues:
        raise ValueError("\n".join(issues))
    suffix = args.suffix if args.suffix is not None else datetime.now().strftime("%Y%m%d-%H%M%S")
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}", suffix):
        raise ValueError("后缀需为 1 至 80 个字母、数字、下划线、点或短横线，以字母或数字开头")
    directory = (args.runs_dir.expanduser() / inputs.profile / suffix).resolve()
    paths = inputs.paths
    for root in [inputs.dataset, inputs.view, *(PROJECT / n for n in ("agent", "lib", "workflow", "scoring", "benchmarks", "evaluation_manifests", "skills", "prompts", "newdata", "dataclean"))]:
        if directory.is_relative_to(root) or root.is_relative_to(directory):
            raise ValueError(f"运行目录与输入或程序目录重叠 {root}")
    directory.mkdir(parents=True, exist_ok=False)
    print(f"本次运行 {directory}", flush=True)
    command = [sys.executable, "-m", "agent.full_experiment_cli",
               "--experiment-dir", str(directory / "validation"), "--test-experiment", str(directory / "test"),
               "--max-rounds", "20", "--patience", "3", "--max-iters", "10000", "--target-score", "1",
               "--replay-timeout", "1800", "--test-replay-timeout", "21600", "--test-scoring-timeout", "28800",
               "--skills-dir", str(PROJECT / "skills")]
    for key, path in paths.items():
        command.extend(["--" + key, str(path)])
    result = subprocess.run(command, cwd=PROJECT)
    if result.returncode:
        return result.returncode
    if not args.composite_only:
        print(score(inputs, directory))
    return 0


def main(argv=None):
    args = parser().parse_args(argv)
    if args.command in ("list", "profiles"):
        for name, p in PROFILES.items():
            print(f"{name:20} {p['prompt']}  {p['historical_validation']} → {p['historical_test']}")
        return 0
    if args.command == "check":
        if args.profile == "all" and args.view:
            raise ValueError("--view 仅适用于单项检查")
        checks = {}
        for name in PROFILES if args.profile == "all" else [args.profile]:
            inputs = Inputs.resolve(name, args.datasets_root, args.view)
            checks[name] = inputs.issues(error_scores=not args.composite_only)
        print(json.dumps({name: {"ready": not missing, "issues": missing} for name, missing in checks.items()},
                         indent=2, ensure_ascii=False))
        return int(any(checks.values()))
    inputs = Inputs.resolve(args.profile, args.datasets_root, getattr(args, "view", None))
    if args.command == "run":
        return run(inputs, args)
    if args.command == "score":
        print(score(inputs, args.run_dir.expanduser()))
    else:
        prepare_view(inputs, args.dest or inputs.view)
        print((args.dest or inputs.view).expanduser().resolve())
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"执行失败 {exc}", file=sys.stderr)
        sys.exit(2)
