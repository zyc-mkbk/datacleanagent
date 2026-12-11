"""Inspect, register, validate, and apply a local cleaning dataset."""
import argparse
import asyncio
from dataclasses import asdict
import json
from pathlib import Path
import sys

from . import datasets
from .prompt_templates import TEMPLATES


def _parser():
    parser = argparse.ArgumentParser(prog="python -m newdata", description="Data Clean Agent 新数据清洗")
    commands = parser.add_subparsers(dest="stage", required=True)
    commands.add_parser("templates", help="查看两套系统提示词和用户说明示例")
    paths = argparse.ArgumentParser(add_help=False)
    for key, label in datasets.ROOTS.items():
        paths.add_argument("--" + key.replace("_", "-"), required=True, help=f"{label}的绝对目录路径")
    commands.add_parser("inspect", parents=[paths], help="列出验证参考表和列名，用于填写对齐键")
    register = commands.add_parser("register", parents=[paths], help="保存清洗配置及各表的验证对齐键")
    register.add_argument("--state", required=True, type=Path, help="保存登记信息的宿主目录")
    register.add_argument("--name", required=True, help="数据集名称")
    register.add_argument("--template", required=True, choices=TEMPLATES, help="任务提示词模板")
    register.add_argument("--keys", required=True, type=Path, help="按相对表名列出对齐字段的 JSON 文件")
    description = register.add_mutually_exclusive_group()
    description.add_argument("--instructions", default="", help="用户任务说明")
    description.add_argument("--instructions-file", type=Path, help="从 UTF-8 文件读取用户任务说明")
    run = argparse.ArgumentParser(add_help=False)
    run.add_argument("--spec", required=True, type=Path, help="登记返回的 spec.json")
    run.add_argument("--validation-experiment", required=True, type=Path, help="本次验证实验目录")
    commands.add_parser("validate", parents=[run], help="启动模型迭代、宿主评分和冻结重放")
    apply = commands.add_parser("apply", parents=[run], help="离线执行这次验证冻结的规则，交付清洗表")
    apply.add_argument("--test-experiment", required=True, type=Path, help="新的实际清洗结果目录")
    return parser


def main(argv=None):
    args = _parser().parse_args(argv)
    if args.stage in {"validate", "apply"}:
        from .pipeline import run
        try:
            return asyncio.run(run(args))
        except (OSError, ValueError, RuntimeError, KeyError) as exc:
            # Only report host-generated status, never model responses or CSV cells.
            print(f"{args.stage} 未完成（{type(exc).__name__}）。请核对登记配置、运行目录及本次 host 报告。", file=sys.stderr)
            return 1
    try:
        if args.stage == "templates":
            result = [asdict(t) for t in TEMPLATES.values()]
        else:
            payload = {key: getattr(args, key) for key in datasets.ROOTS}
            if args.stage == "inspect":
                result = datasets.inspect_inputs(payload)
            else:
                description = args.instructions_file.read_text(encoding="utf-8") if args.instructions_file else args.instructions
                payload.update(name=args.name, instructions=description, prompt_template_id=args.template,
                               key_columns=json.loads(args.keys.read_text(encoding="utf-8")))
                spec = datasets.register(args.state, payload)
                result = {k: spec[k] for k in ("id", "name", "prompt_template_id", "spec_path")}
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    except (OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
