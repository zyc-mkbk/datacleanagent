"""Explicit CLI, kept separate from the established single-code lookup path."""

import argparse
import json
from pathlib import Path


def run(args):
    if args.action == "replay":
        from .replay import FrozenRules

        rules = FrozenRules(args.artifact, expected_sha256=args.sha256)
        return {"decision": rules.classify(args.version, args.code)}

    from .gem import DiagnosisGEM, compare_legacy, prepare_gem

    if args.action == "prepare":
        return prepare_gem(args.source)
    if args.action == "audit":
        return compare_legacy(args.file)
    if args.action == "prefix":
        from .connector import ICD

        icd = ICD(args.version)
        return dict(edition=icd.version, source=icd.source,
                    entries=icd.diagnoses_by_prefix(args.version, args.code))
    if args.action == "map":
        return DiagnosisGEM().lookup(args.version, args.code)

    from .session import Consultation

    job = Consultation(args.directory, args.phase)
    if args.action == "request":
        spec = json.loads(args.spec.read_text(encoding="utf-8"))
        if not isinstance(spec, dict) or set(spec) != {"definition", "candidates"}:
            raise ValueError("文件仅接受 definition 和 candidates")
        packet = job.request(spec["definition"], spec["candidates"])
        return dict(request_sha256=packet["sha256"], codes=str(job.directory / "codes.csv"))
    if args.action == "adopt":
        packet = job.adopt(args.request_sha256, args.selected)
        return dict(adoption_sha256=packet["sha256"], rules=packet["data"]["rules"])
    packet = job.freeze(args.adoption_sha256)
    return dict(sha256=packet["sha256"], artifact=str(job.directory / "frozen.json"))


def cli(argv=None):
    parser = argparse.ArgumentParser(prog="dataclean icd --cohort", description="仅接受公开编码和结构化任务条件")
    actions = parser.add_subparsers(dest="action", required=True)
    prepare = actions.add_parser("prepare", help="首次准备官方映射和历史名称，其他子命令全程离线")
    prepare.add_argument("--source", type=Path, help="仅从指定的本地目录导入固定版本")
    audit = actions.add_parser("audit", help="对照旧项目映射表")
    audit.add_argument("file", type=Path)
    for action in ("prefix", "map", "replay"):
        sub = actions.add_parser(action)
        if action == "replay":
            sub.add_argument("artifact", type=Path)
            sub.add_argument("--sha256", required=True, help="冻结阶段返回的内容摘要")
        sub.add_argument("version", choices=("9", "10"))
        sub.add_argument("code")
    for action in ("request", "adopt", "freeze"):
        sub = actions.add_parser(action)
        sub.add_argument("phase", choices=("dev", "val"))
        sub.add_argument("directory", type=Path, help="每轮审核独立目录")
        if action == "request":
            sub.add_argument("spec", type=Path, help="公开编码请求 JSON")
        elif action == "adopt":
            sub.add_argument("request_sha256")
            sub.add_argument("selected", nargs="+", help="明确采纳的行 id")
        else:
            sub.add_argument("adoption_sha256")
    try:
        result = run(parser.parse_args(argv))
    except FileExistsError:
        parser.error("该审核步骤已完成或目录已存在，请另选新目录")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "文件或审核参数无效")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    cli()
