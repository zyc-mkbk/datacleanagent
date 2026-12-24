"""ICD 诊断和操作字典查询、MONDO 对齐及按需知识关联。默认全程本机。"""

import argparse
import asyncio
from collections import Counter
import csv
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time

import httpx

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from icd_mondo import catalog, mondo
from icd_mondo.align import Budget, SKILL, align
from icd_mondo.knowledge import FOCUS, explore
from lib.terminology.runtime import MODEL, digest, minimax, private_cli, save

FIELDS = (
    "item",
    "table",
    "icd_version",
    "icd_code",
    "system",
    "icd_name",
    "rows",
    "local_status",
    "status",
    "mondo_id",
    "mondo_name",
    "candidate_id",
    "candidate_name",
    "candidate_basis",
    "candidate_count",
    "model_requests",
    "evidence_line",
)
INCOMPLETE = {"failed", "not_run", "budget_limit"}


def load_items(args):
    if args.demo:
        return "public_demo", [catalog.DEMO]
    if args.version is not None:
        kind = "procedures" if args.procedure else "diagnoses"
        return "manual", catalog.manual(kind, args.version, args.items)
    all_local = not args.online and not args.items and not args.pilot
    return "k29", catalog.select(catalog.k29(), args.items, args.pilot, args.all or all_local)


def load_verified(folder, db, keys, all_items, online):
    """Recheck the source and the exact predicate. Never supply saved text to the model."""
    lock = json.loads((folder / "locked.json").read_text())
    output = folder / "mapping.csv"
    evidence = folder / "evidence.jsonl"
    if (
        lock["snapshot"] != mondo.SHA256
        or digest(output) != lock["mapping"]
        or digest(evidence) != lock["evidence"]
    ):
        raise ValueError("映射、证据或本体版本已更改，请重新对齐")
    with output.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if reader.fieldnames != list(FIELDS):
            raise ValueError("映射表字段不匹配")
        rows = list(reader)
    if not rows or len(rows) != len({r["item"] for r in rows}):
        raise ValueError("项目代号重复或映射为空")
    if keys and all_items or len(set(keys)) != len(keys) or set(keys) - {r["item"] for r in rows}:
        raise ValueError("请选择已处理且不重复的项目代号，或使用 --all")
    if online and not keys and not all_items and len(rows) > 1:
        raise ValueError("请明确指定已处理的项目代号或 --all")
    if lock["source"] == "public_demo":
        source = [catalog.DEMO]
    elif lock["source"] == "k29":
        source = catalog.k29()
    elif lock["source"] == "manual":
        kind = {"diagnoses.csv": "diagnoses", "procedures.csv": "procedures"}[rows[0]["table"]]
        source = catalog.manual(kind, rows[0]["icd_version"], [row["icd_code"] for row in rows])
    else:
        raise ValueError("映射来源不受支持")
    lookup = {item.key: item for item in source}
    targets = {}
    with evidence.open(encoding="utf-8") as f:
        for row, line in zip(rows, f, strict=True):
            key = row["item"]
            if keys and key not in keys:
                continue
            item = lookup[key]
            ev = json.loads(line)
            if (
                ev["item"] != key
                or row["icd_code"] != item.code
                or row["icd_version"] != item.version
                or row["system"] != item.system
                or row["table"] != item.kind + ".csv"
                or row["icd_name"] != item.title
                or ev["status"] != row["status"]
                or ev["mondo_id"] != row["mondo_id"]
            ):
                raise ValueError("项目、编码与本机来源不一致")
            if row["status"] != "suggested":
                if keys:
                    raise ValueError("该项目没有通过 MONDO 精确映射核验")
                continue
            matches = db.candidates(item)
            status, code = mondo.classify(item, matches)
            if (
                status != "suggested"
                or code != row["mondo_id"]
                or db.terms[code]["name"] != row["mondo_name"]
                or ev["candidates"] != matches
            ):
                raise ValueError("缺少唯一且一致的 MONDO 证据")
            targets[key] = code
    if not targets:
        raise ValueError("没有经过核验的 MONDO 建议可查询")
    return lock["source"], targets


async def map_items(dest, source, items, db, budget, report):
    counts, coverage, targets = Counter(), Counter(), {}
    by_system = {}
    agent_runs, skills_read = 0, 0
    output = dest / "mapping.csv"
    evidence = dest / "evidence.jsonl"
    with (
        output.open("x", encoding="utf-8-sig", newline="") as stream,
        evidence.open("x", encoding="utf-8") as f,
    ):
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for line, item in enumerate(items, 1):
            result = await align(item, db, budget)
            status, code = result["status"], result["mondo_id"]
            if status == "suggested":
                targets[item.key] = code
            name = db.terms[code]["name"] if code else ""
            hits = {r["id"]: r for r in result.get("extra_candidates", [])}
            hits.update({r["id"]: r for r in result["candidates"]})
            candidate = result["candidate_id"] or code
            if not candidate and status == "review" and len(hits) == 1 and budget is None:
                candidate = next(iter(hits))
            match = hits.get(candidate, {})
            agent_runs += int(result["model_requests"] > 0)
            skills_read += int(result.get("skill_read", False))
            by_system.setdefault(item.system, Counter())[status] += 1
            f.write(json.dumps(dict(item=item.key, **result), ensure_ascii=False) + "\n")
            writer.writerow(
                (
                    item.key,
                    item.kind + ".csv",
                    item.version,
                    item.code,
                    item.system,
                    item.title,
                    item.count or "",
                    result["local_status"],
                    status,
                    code,
                    name,
                    candidate if not code else "",
                    match.get("name", "") if not code else "",
                    "|".join(match.get("evidence", [])),
                    len(hits),
                    result["model_requests"],
                    line,
                )
            )
            counts[status] += 1
            coverage[status] += item.count
            if source == "public_demo":
                print("示例", item.system, item.code, item.title, status, code, name, flush=True)
            if budget and result["model_requests"]:
                stream.flush()
                f.flush()
                print(
                    item.key,
                    status,
                    "读取 Skill",
                    result.get("skill_read", False),
                    "脚本",
                    len(result.get("scripts", [])),
                    "累计模型请求",
                    budget.used,
                    flush=True,
                )
    save(
        dest / "locked.json",
        dict(source=source, snapshot=mondo.SHA256, mapping=digest(output), evidence=digest(evidence)),
    )
    report.update(
        items=len(items),
        records=sum(coverage.values()),
        statuses=dict(counts),
        records_by_status=dict(coverage),
        by_system=by_system,
        alignment_sessions=agent_runs,
        skill_reads=skills_read,
    )
    print("映射表", output, dict(counts), flush=True)
    return targets


async def run(args):
    start = time.monotonic()
    db = mondo.Mondo(mondo.read_snapshot())
    if args.reuse:
        source, targets = load_verified(args.reuse, db, args.items, args.all, args.online)
    else:
        source, items = load_items(args)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    dest = catalog.OUTPUT / ("knowledge" if args.reuse else "runs") / stamp
    dest.mkdir(mode=0o700, parents=True)
    print("结果目录", dest, flush=True)
    report = dict(
        status="incomplete",
        source=source,
        version=mondo.VERSION,
        url=mondo.URL,
        mode="local",
        online_requested=args.online,
        model_requests=0,
        icd_source=catalog.DEMO_SOURCE if source == "public_demo" else "MIMIC-IV 3.1 ICD dictionaries",
    )
    if args.reuse:
        report["reused_mapping"] = digest(args.reuse / "mapping.csv")
    budget = None
    summary = dest / "summary.json"
    save(summary, report)
    try:
        if args.online and (args.reuse or any(x.title and x.is_diagnosis for x in items)):
            budget = Budget(minimax(project_only=source != "public_demo"), args.max_requests)
            report.update(mode="agent", model=MODEL, request_limit=budget.limit)
            if not args.reuse:
                report["skill"] = digest(SKILL / "SKILL.md")
            print("MiniMax-M3 按量计费，模型请求上限", budget.limit, flush=True)
        if not args.reuse:
            targets = await map_items(dest, source, items, db, budget, report)
        partial = bool(set(report.get("statuses", {})) & INCOMPLETE)
        if args.relations:
            terms = {}
            knowledge = dest / "knowledge.json"
            save(knowledge, dict(items=targets, terms=terms))
            for code in dict.fromkeys(targets.values()):
                terms[code] = await explore(db, code, args.focus, budget)
                if budget and terms[code]["model_requests"]:
                    save(knowledge, dict(items=targets, terms=terms))
            save(knowledge, dict(items=targets, terms=terms))
            report["knowledge_sha256"] = digest(knowledge)
            if source == "public_demo":
                labels = {
                    "parents": "父类",
                    "children": "子类",
                    "synonyms": "同义词",
                    "identifiers": "外部标识",
                }
                for term in terms.values():
                    for kind, pages in term["pages"].items():
                        first = pages["0"]
                        examples = [r["name"] if isinstance(r, dict) else r for r in first["rows"][:2]]
                        print(labels[kind], first["total"], "项", " / ".join(examples), flush=True)
            report["relations"] = dict(Counter(v["status"] for v in terms.values()))
            report["verified_ids"] = len(terms)
            partial = partial or any(v["status"] != "queried" for v in terms.values())
            print(
                "知识关联",
                knowledge,
                report["relations"] if terms else "没有通过精确映射核验的疾病",
                flush=True,
            )
        report["status"] = "partial" if partial else "complete"
    finally:
        if budget:
            report.update(model_requests=budget.used, key_switches=budget.switches)
            if budget.stop or (budget.used >= budget.limit and report["status"] != "complete"):
                report["stop_reason"] = budget.stop or "budget_limit"
            await budget.model.client.close()
        report["seconds"] = round(time.monotonic() - start, 2)
        save(summary, report)
    if report["status"] != "complete":
        raise SystemExit("部分项目未完成。已保留映射和调用记录，请查看 summary.json 与 evidence.jsonl。")
    return dest


@private_cli()
def cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--prepare", action="store_true", help="下载并校验固定版 MONDO，无需 Key")
    modes.add_argument("--demo", action="store_true", help="用公开 ICD-10-CM 示例验证，不读取 K29")
    modes.add_argument("--version", choices=("9", "10"), help="手动输入 ICD 版本，后面跟编码")
    modes.add_argument(
        "--all-tables", "--k29", dest="k29", action="store_true", help="本机清洗后的 K29 诊断、操作两表"
    )
    modes.add_argument("--reuse", type=Path, help="复核已有批次，只查已对齐疾病的关系")
    parser.add_argument("--procedure", action="store_true", help="手动输入操作编码，需指定 --version")
    batch = parser.add_mutually_exclusive_group()
    batch.add_argument("--all", action="store_true", help="选择全部项目，--online 会计费")
    batch.add_argument("--pilot", action="store_true", help="两版各 15 个常见诊断")
    parser.add_argument(
        "--online", action="store_true", help="调用 MiniMax-M3，发送当前 ICD 术语及公开候选"
    )
    parser.add_argument("--relations", action="store_true", help="只为已通过核验的编码查询 MONDO")
    parser.add_argument("--focus", choices=tuple(FOCUS), help="按需选择层级、别名与标识符，或让 Agent 决定")
    parser.add_argument("--max-requests", type=int, metavar="N", help="本次模型请求总上限，含轮换，默认 24")
    parser.add_argument("items", nargs="*", help="手动编码或已有索引中的项目代号")
    args = parser.parse_args(argv)
    if args.prepare and (args.items or args.online or args.relations):
        parser.error("--prepare 请单独运行")
    if args.demo and args.items or args.procedure and not args.version:
        parser.error("内置示例不接受自定义输入，--procedure 需指定 --version")
    if args.pilot and not args.k29 or args.all and not (args.k29 or args.reuse):
        parser.error("--pilot 仅限 K29，--all 仅限 K29 或已有映射")
    if args.reuse and not args.relations or args.focus and not args.relations:
        parser.error("--reuse 和 --focus 需与 --relations 连用")
    if args.max_requests is not None and (not args.online or args.max_requests < 1):
        parser.error("--max-requests 需与 --online 连用且为正整数")
    if args.online and args.k29 and not (args.items or args.all or args.pilot):
        parser.error("联网处理 K29 需明确指定项目代号、--pilot 或 --all")
    args.max_requests = args.max_requests or 24
    args.focus = args.focus or "auto"
    try:
        if args.prepare:
            print("本机 MONDO", mondo.VERSION, mondo.prepare())
            return
        return asyncio.run(run(args))
    except httpx.HTTPError as exc:
        raise SystemExit(f"MONDO 下载失败 {type(exc).__name__}") from None
    except (ValueError, OSError, KeyError, TypeError) as exc:
        if isinstance(exc, ValueError) and type(exc) is ValueError:
            raise SystemExit(str(exc)) from None
        raise SystemExit(f"输入或结果校验失败 {type(exc).__name__}") from None


if __name__ == "__main__":
    cli()
