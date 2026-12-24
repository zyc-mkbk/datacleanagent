"""One CLI for all registered knowledge sources. CSV queries are local by construction."""

import argparse
import asyncio
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path

import httpx

from . import Resource, available
from .batch import run_csv

OUT = Path(__file__).resolve().parent / "output"


def arguments(default=None, argv=None):
    parser = argparse.ArgumentParser(
        description="清洗后独立查词。只接受公开术语，表格模式全程在本机运行。", allow_abbrev=False
    )
    if default is None:
        parser.add_argument("resource", choices=["list", "check", *available()])
        parser.add_argument(
            "--include-remote", action="store_true", help="check 时也用内置公开词条检查远程知识库"
        )
    else:
        parser.set_defaults(resource=default)
    parser.add_argument("term", nargs="?", help="英文术语或标准编码")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--demo", action="store_true", help="公开示例，无需临床数据")
    group.add_argument("--prepare", action="store_true", help="准备当前资源的本机字典")
    group.add_argument("--csv", type=Path, help="本机 CSV 或 CSV.GZ，不调用外部服务")
    parser.add_argument("--column", help="只提取指定列")
    parser.add_argument("--split", help="拆分同一格中多个术语的分隔符，如逗号")
    parser.add_argument("--leaf", help="层级名称只取末段，例如竖线分隔的诊断路径")
    if default in (None, "icd"):
        versions = parser.add_mutually_exclusive_group()
        versions.add_argument("--version", choices=["9", "10"], help="指定美国 ICD 诊断码版本")
        versions.add_argument("--version-column", help="编码版本列名")
    else:
        parser.set_defaults(version=None, version_column=None)
    parser.add_argument("--relations", action="store_true", help="取本知识库的直接关系或属性")
    parser.add_argument("--online", action="store_true", help="单个公开术语另启 MiniMax-M3 会话，按量计费")
    parser.add_argument("--max-requests", type=int, help="单次模型请求总上限，含重试，默认 8")
    args = parser.parse_intermixed_args(argv)
    if getattr(args, "include_remote", False) and args.resource != "check":
        parser.error("--include-remote 仅用于 check")
    if args.resource in ("list", "check"):
        if any(
            v is not None and v is not False
            for k, v in vars(args).items()
            if k not in ("resource", "include_remote")
        ):
            parser.error("list 和 check 不接受自定义查询或数据")
        return args
    if sum(bool(x) for x in (args.demo, args.prepare, args.csv, args.term)) != 1:
        parser.error("请选择一个公开术语、--demo、--prepare 或 --csv。旧联合命令请用 ./dataclean icd-mondo")
    if args.max_requests is not None and (not args.online or not 1 <= args.max_requests <= 16):
        parser.error("--max-requests 仅搭配 --online 使用（1 至 16）")
    if args.resource != "icd" and (args.version or args.version_column):
        parser.error("版本选择仅用于 ICD")
    if args.prepare and (
        args.resource not in ("icd", "mondo") or args.online or args.relations or args.version
    ):
        parser.error("--prepare 只支持独立运行 icd 或 mondo")
    if args.csv:
        if not args.column or args.online or available()[args.resource].remote:
            parser.error("表格需指定 --column，禁止启用远程服务或 --online")
        if any(s is not None and len(s) != 1 for s in (args.leaf, args.split)):
            parser.error("分隔符必须为一个字符")
    elif any(v is not None for v in (args.column, args.split, args.leaf, args.version_column)):
        parser.error("表格选项必须和 --csv 一起使用")
    return args


async def run(args):
    name = args.resource
    if name == "list":
        for k, spec in available().items():
            print(k, "远程术语服务" if spec.remote else "本地知识库", "示例", spec.demo)
        return
    if args.prepare:
        if name == "icd":
            from icd_agent.sources import prepare
        else:
            from mondo_agent.ontology import prepare
        print(name, prepare())
        return
    dest = OUT / name / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True, mode=0o700)
    if name == "check":
        from .check import check

        data = await check(args.include_remote)
        data["timestamp_utc"] = dest.name
        for alias, row in data["checks"].items():
            print(alias, row["status"], row.get("entry", {}).get("id", ""), row.get("error", ""))
    elif args.csv:
        data = await run_csv(
            name,
            args.csv,
            args.column,
            dest,
            relations=args.relations,
            version=args.version,
            version_column=args.version_column,
            split=args.split,
            leaf=args.leaf,
        )
        print("输入行数", data["input_rows"], "独立查询", data["distinct_queries"], "模型请求", 0)
    else:
        resource = Resource(name, **({"version": args.version} if args.version else {}))
        term = args.term or ("518.81" if args.version == "9" else resource.demo)
        if args.online:
            from .agent import ask

            print("MiniMax-M3 按量计费，模型请求上限", args.max_requests or 8, flush=True)
            data = await ask(resource, term, args.relations, args.max_requests or 8)
            print("Agent", data["status"], "实际模型请求", data["model_requests"])
        else:
            result = await resource.query(term, relations=args.relations)
            data = dict(
                resource=name,
                mode="service" if resource.remote else "local",
                result=result,
                model_requests=0,
                status="complete",
            )
        if data["result"]:
            r = data["result"]
            print(r["resource"], r["status"], "条目数", len(r["entries"]))
            for row in r["entries"][:5]:
                print(row.get("system", ""), row["id"], row["name"])
            if r["relations"]:
                print("关系或属性", ", ".join(r["relations"]))
    (dest / "summary.json").write_text(
        json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print("结果目录", dest, flush=True)
    if data.get("status") == "failed":
        raise SystemExit("本轮查询未完成，详见该批次的 summary.json")
    return dest


def cli(default=None, argv=None):
    args = arguments(default, argv)
    prev = os.umask(0o077)
    logger = logging.getLogger("as")
    disabled, logger.disabled = logger.disabled, True
    try:
        return asyncio.run(run(args))
    except (ValueError, OSError, httpx.HTTPError) as exc:
        raise SystemExit(
            str(exc) if type(exc) is ValueError else f"知识源访问失败 {type(exc).__name__}"
        ) from None
    finally:
        logger.disabled = disabled
        os.umask(prev)
