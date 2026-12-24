"""Export one immutable, joinable LOINC proposal per K29 laboratory item. No model calls."""

import argparse
import json
import os
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

if __package__:
    from .agent import ROOT, OUT, digest, save
    from .lab_table import LabTable, LABS, DICTIONARY
    from .report import read, table
    from .tools import CODE
else:
    from agent import ROOT, OUT, digest, save
    from lab_table import LabTable, LABS, DICTIONARY
    from report import read, table
    from tools import CODE


def successful(e):
    return e.get("http") == 200 and not e.get("failure")


def outcome(r, fluid, units):
    """Separate execution, catalogue validity and semantic sufficiency."""
    if r is None:
        return "not_run", "", {}
    decision = r.get("decision") or {}
    status = decision.get("status")
    retrieved = any(successful(e) and e["action"] in ("search", "expand") for e in r["api"])
    if (r.get("failure") or status not in ("mapped", "review", "unmatched") or not retrieved
            or not any(s["exit_code"] == 0 for s in r["scripts"])):
        return "failed", r.get("failure") or "未完成脚本、检索或结构化答复", {}
    code = decision.get("code", "")
    if status != "mapped":
        if code:
            return "review", "状态与候选编码不一致", {}
        if status == "unmatched" and any(e.get("failure") for e in r["api"]):
            return "review", "术语请求未全部完成", {}
        return status, decision.get("missing", ""), {}
    definition = r["definitions"].get(code, {})
    if not (CODE.fullmatch(code) and code == r["verified_code"] == definition.get("code")
            and definition.get("display") and definition.get("STATUS") == "ACTIVE"
            and definition.get("inactive", "").lower() != "true"
            and r.get("version") and definition.get("version") == r["version"]
            and any(successful(e) and e["action"] == "lookup" and e["params"].get("code") == code
                    for e in r["api"])):
        return "review", "缺少本项官方有效编码核验", {}
    flags = []
    if "table_reads" in r and "labs.csv" not in r["table_reads"]:
        flags.append("未查原表单位")
    if not all(definition.get(k) for k in ("COMPONENT", "PROPERTY", "SYSTEM", "TIME_ASPCT", "SCALE_TYP")):
        flags.append("定义缺少关键属性")
    if fluid == "Blood" and definition.get("SYSTEM") in ("Bld", "Ser/Plas", "Ser", "Plas", "BldA", "BldV"):
        flags.append("Blood 缺少具体标本依据")
    if len(units) != 1 or units[0] in ("", "N/A", "[unknown]"):
        flags.append("单位不唯一或缺失")
    if definition.get("METHOD_TYP"):
        flags.append("复核特定检测方法")
    if decision.get("missing", "").strip() not in ("", "无", "无。", "无需补充"):
        flags.append("模型报告信息缺口")
    return ("review" if flags else "suggested"), "；".join(flags), definition


def make_row(data, key, result):
    itemid = data.keys[key]
    project = data.project(key)
    units = data.units(key)
    status, flag, definition = outcome(result, project["fluid"], units)
    decision = (result or {}).get("decision") or {}
    return dict(source_table=data.labs.name, itemid=itemid, **project,
                units=json.dumps(units, ensure_ascii=False), n_records=int(data.catalog.at[itemid, "rows"]),
                status=status, agent_status=decision.get("status", ""), proposed_code=decision.get("code", ""),
                catalog_verified=int(bool(definition)), loinc_code=definition.get("code", "") if status == "suggested" else "",
                proposed_name=definition.get("display", ""), loinc_version=definition.get("version", ""),
                system=definition.get("SYSTEM", ""), method=definition.get("METHOD_TYP", ""),
                review_reason=flag, evidence=decision.get("reason", ""), missing=decision.get("missing", ""),
                context_effect=decision.get("context_effect", ""))


def validate_join(data, path):
    """Use an actual many-to-one join. Never write event rows or drop unmatched keys."""
    index = pd.read_csv(path, dtype=str, keep_default_na=False)
    if not index.source_table.eq(data.labs.name).all() or set(index.itemid) != set(data.catalog.index):
        raise ValueError("映射键与来源不一致。")
    linked = data.events[["itemid"]].merge(index[["itemid", "status"]], how="left",
                                           on="itemid", validate="many_to_one", sort=False)
    if not linked.itemid.equals(data.events.itemid) or linked.status.isna().any() or linked.status.eq("").any():
        raise ValueError("联接后出现增行、丢行、错序或未知状态。")
    if not index.set_index("itemid").n_records.astype(int).sort_index().equals(data.catalog.rows.sort_index()):
        raise ValueError("逐项记录数不一致。")
    return linked.status.value_counts().to_dict()


def local_export(dest, labs=None, dictionary=None, reuse=None):
    """Local index needs only the input tables. Reuse requires the exact original K29 sample."""
    labs, dictionary = labs or LABS, dictionary or DICTIONARY
    if reuse is not None:
        source = LabTable
        if "icu/chartevents.csv" in read(reuse / "settings.json").get("source", {}):
            if __package__:
                from .clean_tables import CleanTables
            else:
                from clean_tables import CleanTables
            source = CleanTables
        return export(source.k29(labs, dictionary), reuse, dest)
    source = {"labs": digest(labs), "dictionary": digest(dictionary)}
    data = LabTable(labs, dictionary, {})
    data.source = source
    return write_bundle(data, {}, dest, "index", None, {})


def export(data, run, dest):
    settings = read(run / "settings.json")
    if settings["sha256"]["output/selection.json"] != digest(OUT / "selection.json"):
        raise ValueError("批次选样校验失败。")
    mode = settings.get("mode", "summary")
    keys = settings["items"]
    if mode not in {"summary", "table"} or not keys or len(set(keys)) != len(keys):
        raise ValueError("批次模式或项目清单异常。")
    if mode == "summary" and set(keys) - set(data.pilot):
        raise ValueError("历史批次只能复用原选样项目。")
    if mode == "table" and settings.get("source") != data.source:
        raise ValueError("事件表或字典与运行批次不对应。")
    if set(keys) - set(data.keys):
        raise ValueError("批次含未知项目。")
    versions, results = set(), {}
    for key in keys:
        name = f"{key}.json"
        r = read(run / name)
        if r["item"] != key or (mode == "table") != ("table_reads" in r):
            raise ValueError("结果编号或输入模式不符。")
        if r.get("version"):
            versions.add(r["version"])
        results[key] = r
    if len(versions) > 1:
        raise ValueError("同一批次混用了不同的 LOINC 版本。")
    return write_bundle(data, results, dest, mode, next(iter(versions), None), settings)


def write_bundle(data, results, dest, mode, version, settings):
    data.verify_sources()
    rows = [make_row(data, k, results.get(k)) for k in data.keys]
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    # Store the exact evidence separately from source data and the post-lock reference.
    if results:
        evidence = dest / "evidence"
        evidence.mkdir(mode=0o700)
        save(evidence / "settings.json", settings)
        for key, item in results.items():
            save(evidence / f"{key}.json", item)
    table(dest / "mapping.csv", rows, rows[0])
    if results:
        table(dest / "processed.csv", [x for x in rows if x["status"] != "not_run"], rows[0])
    joined = validate_join(data, dest / "mapping.csv")
    summary = dict(mode=mode, source=data.source, records=len(data.events), items=len(rows),
                   unique_names=int(data.catalog.label.nunique()), attempted=len(results),
                   attempted_records=sum(x["n_records"] for x in rows if x["status"] != "not_run"),
                   catalogue_verified=sum(x["catalog_verified"] for x in rows),
                   statuses=dict(Counter(x["status"] for x in rows)), records_by_status=joined,
                   version=version, join_valid=True, source_unchanged=True,
                   exporter_sha256=digest(Path(__file__)))
    save(dest / "summary.json", summary)
    hashes = {str(p.relative_to(dest)): digest(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    save(dest / "locked.json", {"sha256": hashes, "utc": datetime.now(timezone.utc).isoformat()})
    return summary


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="已有的脚本运行目录")
    parser.add_argument("dest", type=Path, help="新的输出目录，禁止覆盖")
    args = parser.parse_args()
    print(json.dumps(local_export(args.dest, reuse=args.run), ensure_ascii=False, indent=2))
