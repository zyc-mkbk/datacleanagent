"""Offline reporting. This file never imports the Agent, a model or a network client."""

import csv
import hashlib
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
RUN = ROOT / "output/pilot"
STATUS = {"mapped": "匹配", "review": "待复核", "unmatched": "无合适候选", "failed": "运行失败"}


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def table(path, rows, fields):
    with path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for row in rows:
            # Make model-generated text inert when the CSV is opened in a spreadsheet.
            w.writerow({k: "'" + v if isinstance(v, str) and v.lstrip().startswith(("=", "+", "-", "@"))
                        else v for k, v in row.items()})


def check(condition, message):
    if not condition:
        raise ValueError(message)


def check_entry(src, r, version):
    item = src["project"]["item"]
    check(item == r["item"] and r["status"] in STATUS, f"{item} 编号或状态不符")
    check(not r["context_used"] or r["context"] == src["context"], f"{item} 补查记录不符")
    if r["status"] != "failed":
        check(r["skill_read"] and not r["api_errors"] and r["searches"], f"{item} 工具记录不完整")
        check(not src["project"]["ambiguous"] or r["context_used"], f"{item} 缺少必要补查")
    hits = {row["code"] for rows in r["searches"].values() for row in rows}
    check(r["checked"].keys() <= hits, f"{item} 出现未检索的编码")
    check(all(d.get("version") == version for d in r["checked"].values()), f"{item} 版本不符")
    if r["status"] != "mapped":
        check(not r["code"] and not r["name"], f"{item} 未确认项不应填写编码")
        return
    code = r["code"]
    detail = r["checked"].get(code, {})
    check(r["skill_read"] and r["reason"] and not r["api_errors"], f"{item} 缺少依据或接口报错")
    check(not src["project"]["ambiguous"] or r["context_used"], f"{item} 缺少补查")
    check(detail.get("STATUS") == "ACTIVE" and detail["display"] == r["name"]
          and detail["code"] == code and r["proposal"] == {"status": "mapped", "code": code},
          f"{item} 编码、名称或有效性不符")


def cost(usage):
    # MiniMax-M3 standard, <=512k tokens per request. This is not an invoice.
    if not usage or usage["input_tokens"] > 512000:
        return None
    cached = usage["cache_input_tokens"]
    regular = usage["input_tokens"] - cached
    return round((regular * 2.10 + cached * 0.42 + usage["output_tokens"] * 8.40) / 1e6, 6)


def explanation(r):
    """Flag reversed plasma translations in the handoff table; keep original JSON intact."""
    english = " ".join(d["display"].lower() for d in r["checked"].values())
    if ("platelet poor plasma" in english and "platelet rich plasma" not in english
            and "富血小板血浆" in r["reason"]):
        return ("术语纠正：官方 Platelet poor plasma 指贫血小板血浆（PPP）。"
                "模型将标本译反。请按英文定义核实标本，原回答仅保留在证据文件。")
    return r["reason"]


def counts(entries):
    # Preserve support for the original locked pilot's "cache" field.
    events = [e for r in entries for e in r["api"] if e.get("action") != "blocked"]
    cached = sum(e["cached"] if "cached" in e else e["cache"] for e in events)
    tokens = Counter()
    for r in entries:
        tokens.update(r["usage"] or {})
    fees = [cost(r["usage"]) for r in entries]
    return dict(model_requests=sum(r["model_requests"] for r in entries),
                loinc_requests=len(events) - cached, cache_hits=cached,
                seconds=round(sum(r["seconds"] for r in entries), 2), tokens=dict(tokens),
                estimated_cny=round(sum(fees), 6) if None not in fees else None)


def verify(root):
    lock = read(root / "locked.json")
    for name, expected in lock["sha256"].items():
        check(sha(root / name) == expected, "锁定结果发生变化：" + name)
    return lock


def finish(root=RUN):
    if (root / "locked.json").is_file():
        verify(root)
        return read(root / "summary.json")
    meta = read(root / "run.json")
    for name, expected in meta["sha256"].items():
        check(sha(root.parent.parent / name) == expected, "清单或程序发生变化：" + name)
    fix = meta.get("context_fix")
    if fix:
        original = root / fix["original_manifest"]
        for name, expected in read(original)["sha256"].items():
            base = root.parent.parent if name.startswith("output/") else original.parent
            check(sha(base / name) == expected, "修复前的清单或程序发生变化：" + name)
        for name, expected in fix["unchanged"].items():
            check(sha(root / "evidence" / name) == expected, "保留项发生变化：" + name)
        for name, expected in fix["retried"].items():
            path = root / "attempts" / f"{Path(name).stem}-{expected[:12]}.json"
            check(sha(path) == expected, "原始重试记录发生变化：" + name)
    sample = read(root.parent / "selection.json")
    labs = sample["pilot"]
    check(len(labs) == len({x["itemid"] for x in labs}) == 30, "样本必须为 30 个独立项目")
    check(Counter(l["group"] for l in labs) == {"常见": 10, "同名": 10, "单位": 10}, "分组不符")
    evidence = sorted((root / "evidence").glob("T*.json"))
    check(len(evidence) == 30, f"已完成 {len(evidence)}/30，未锁定")
    results, rows, logs, definitions = [], [], [], []
    for lab, path in zip(labs, evidence, strict=True):
        p, r = lab["project"], read(path)
        check_entry(lab, r, meta["version"])
        check(r["status"] != "failed", f"{r['item']} 执行失败，请先运行 run 重试")
        results.append(r)
        rows.append(dict(编号=r["item"], 分组=lab["group"], itemid=lab["itemid"], 检验名=p["label"],
                         标本=p["fluid"], 类别=p["category"], 单位=" | ".join(x or "空" for x in lab["unit_counts"]),
                         记录行数=lab["rows"], 状态=STATUS[r["status"]], LOINC=r["code"], 标准名=r["name"],
                         未采纳的模型建议=r["proposal"]["code"] if r["proposal"] and not r["code"] else "",
                         已核对编码=" | ".join(r["checked"]), 模型说明及核对提示=explanation(r), 待核实=r["missing"],
                         补查影响=r["context_effect"], 程序核验=r["guard"]))
        for query, hits in r["searches"].items():
            for rank, hit in enumerate(hits, 1):
                detail = r["checked"].get(hit["code"], {})
                definitions.append(dict(编号=r["item"], 检验名=p["label"], 检索词=query, 排位=rank,
                                        LOINC=hit["code"], 标准名=detail.get("display", hit["name"]),
                                        核对过详情=bool(detail), 采纳=hit["code"] == r["code"],
                                        版本=meta["version"], 状态=detail.get("STATUS", hit["status"]),
                                        **{k: detail.get(k, "") for k in (
                                            "COMPONENT", "PROPERTY", "TIME_ASPCT", "SYSTEM", "SCALE_TYP", "METHOD_TYP")}))
        c = counts([r])
        logs.append(dict(编号=r["item"], 读取Skill=r["skill_read"], 补查上下文=r["context_used"],
                         工具调用=" > ".join(x["name"] for x in r["calls"]), 模型请求=c["model_requests"],
                         官方请求=c["loinc_requests"], 缓存命中=c["cache_hits"], **c["tokens"],
                         估算元=c["estimated_cny"], 秒=c["seconds"]))
    table(root / "mapping.csv", rows, rows[0])
    table(root / "review.csv", [row for row in rows if row["状态"] != STATUS["mapped"]], rows[0])
    table(root / "calls.csv", logs, logs[0])
    if definitions:
        table(root / "candidates.csv", definitions, definitions[0])
    attempts = sorted((root / "attempts").glob("*.json"))
    total = counts(results + [read(path) for path in attempts])
    summary = dict(model=meta["model"], loinc_version=meta["version"], source_items=sample["items"],
                   source_rows=sample["records"], selected_items=len(labs), selected_rows=sum(x["rows"] for x in labs),
                   statuses={s: sum(r["status"] == s for r in results) for s in STATUS},
                   by_group={g: dict(Counter(r["status"] for x, r in zip(labs, results) if x["group"] == g))
                             for g in ("常见", "同名", "单位")},
                   skill_reads=sum(r["skill_read"] for r in results),
                   context_used=sum(r["context_used"] for r in results),
                   earlier_attempts=len(attempts), pilot_usage=total, final_attempts_usage=counts(results),
                   note="仅统计30项及已保存重试，排除公开连通性测试和合成样例。匹配数量不代表准确率。")
    if fix:
        summary["note"] += f"已保留修正工具前完成的 {len(fix['unchanged'])} 项。{fix['interrupted']} 中断前的未保存用量不在统计内。"
    write(root / "summary.json", summary)
    names = ("run.json", "mapping.csv", "review.csv", "calls.csv", "summary.json")
    files = [root.parent / "selection.json", *evidence, *attempts, *(root / n for n in names)]
    files += sorted(p for p in (root / "protocol").rglob("*") if p.is_file())
    if definitions:
        files.append(root / "candidates.csv")
    write(root / "locked.json", {"locked_at": datetime.now(timezone.utc).isoformat(),
                                 "sha256": {os.path.relpath(p, root): sha(p) for p in files}})
    verify(root)
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    try:
        print(json.dumps(finish(), ensure_ascii=False, indent=2))
    except (FileNotFoundError, ValueError) as exc:
        raise SystemExit(str(exc)) from None
