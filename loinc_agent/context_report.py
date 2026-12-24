"""Post-lock agreement only. Never imported by the Agent, the table reader or the local ranker."""

import argparse
import csv
import os
from collections import Counter
from pathlib import Path

from postcheck import REFERENCE, REF_SHA
from report import RUN, read, sha, table, verify, write
from tools import CODE

AXES = {"COMPONENT":"成分", "PROPERTY":"测量属性", "TIME_ASPCT":"时间",
        "SYSTEM":"标本/系统", "SCALE_TYP":"量表", "METHOD_TYP":"方法"}


def csv_rows(path):
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def align_reference(item, references):
    matches = [x for x in references if item["itemid"] == x["itemid (omop_source_code)"]
               and all(item[k] == x[k] for k in ("label", "fluid", "category"))
               and x["omop_vocabulary_id"] == "LOINC" and x["omop_standard_concept"] == "S"]
    if len(matches) != 1:
        raise ValueError("参考项目无唯一字典对应")
    ref = matches[0]
    return ref if CODE.fullmatch(ref["omop_concept_code"]) and ref["sssom_confidence"] != "0" else None


def metrics(ranks, comparable, key):
    stats = Counter({k: 0 for k in ("top1", "top3", "pool", "changed", "gained", "lost")})
    for k, code in comparable.items():
        current = ranks[k][key]
        default = ranks[k]["summary"]
        if len(set(current)) != len(current) or set(current) != set(default):
            raise ValueError("实验组候选不一致")
        stats["pool"] += code in current
        stats["top1"] += code in current[:1]
        stats["top3"] += code in current[:3]
        stats["changed"] += current[:1] != default[:1]
        stats["gained"] += code in current[:1] and code not in default[:1]
        stats["lost"] += code not in current[:1] and code in default[:1]
    return dict(n=len(comparable), **stats)


def score(baseline, local, dest):
    for folder in (baseline, local, RUN):
        verify(folder)
    metadata = read(baseline / "summary.json")
    protocol = read(local / "protocol.json")
    if (protocol["archive_sha256"] != sha(RUN / "locked.json") or protocol["source"] != metadata["source"]
            or metadata["mode"] != "summary" or metadata["source"] != read(RUN.parent/"selection.json")["source_sha256"]):
        raise ValueError("对照的选样或批次来源不一致")
    original = csv_rows(baseline / "processed.csv")
    ranks = read(local / "rankings.json")
    audit = {r["item"]: r for r in read(local / "audit.json")}
    keys = {r["item"] for r in original}
    if keys != set(ranks) or keys != set(audit) or len(keys) != len(original):
        raise ValueError("对照的项目不一致")
    definitions = read(RUN / "audit/reference_definitions.json")
    if definitions["version"] != metadata["version"] or definitions["locked_at"] != verify(RUN)["locked_at"]:
        raise ValueError("参考定义的术语版本或来源不一致")
    if sha(REFERENCE) != REF_SHA:
        raise ValueError("参考版本校验失败")
    refs = csv_rows(REFERENCE)
    comparable, comparisons, conf, delta = {}, [], Counter(), Counter()
    matches = conflicts = unavailable = method_or_system = 0
    for row in original:
        k = row["item"]
        proposal = row["proposed_code"] if row["catalog_verified"] == "1" else ""
        ref = align_reference(row, refs)
        code, diff = "", []
        if ref is not None:
            code = comparable[k] = ref["omop_concept_code"]
            conf[ref["sssom_confidence"] or "unknown"] += 1
            if proposal == code:
                label = "一致"
                matches += 1
            elif not proposal:
                label = "未定码"
            else:
                label = "不一致"
                conflicts += 1
                chosen = read(baseline / "evidence" / f"{k}.json")["definitions"][proposal]
                other = definitions["details"][k]
                if (other.get("code") != code or chosen.get("code") != proposal
                        or not all(z["version"] == metadata["version"] for z in (chosen, other))):
                    raise ValueError("核对定义与编码不一致")
                diff = [field for field in AXES if chosen.get(field, "") != other.get(field, "")]
                delta.update(diff)
                method_or_system += bool(set(diff).intersection({"METHOD_TYP", "SYSTEM"}))
        else:
            label = "无可比参考"
            unavailable += 1
        tops = {arm: codes[0] if codes else "" for arm, codes in ranks[k].items()}
        comparisons.append(dict(
            编号=k, itemid=row["itemid"], 检验名称=row["label"], 标本=row["fluid"], 类别=row["category"],
            单位=row["units"], 旧Agent候选=proposal, 候选名称=row["proposed_name"],
            历史编码=code, 历史术语=ref["omop_concept_name"] if ref else "",
            历史置信=(ref["sssom_confidence"] or "未填") if ref else "", 旧Agent对照=label,
            定义分歧="、".join(AXES[f] for f in diff), 复核提示=row["review_reason"],
            有数值="是" if audit[k]["numeric_examples_possible"] else "否",
            共检线索="、".join(audit[k]["common_test_names"]), 离线候选数=len(ranks[k]["summary"]),
            参考在候选中=("是" if code in ranks[k]["summary"] else "否") if code else "",
            摘要首选=tops["summary"], 加共检首选=tops["cotests"],
            **{f"加样本首选_{s}":tops[f"rows_{s}"] for s in protocol["seeds"]}))
    numeric = {k: c for k, c in comparable.items() if audit[k]["numeric_examples_possible"]}
    arms = ["summary", "cotests", *(f"rows_{s}" for s in protocol["seeds"])]
    stats = dict(items=len(keys), comparable=len(comparable), unavailable=unavailable,
                 historical_proposal=dict(matches=matches, conflicts=conflicts, confidence=dict(conf),
                    axis_differences=dict(delta), method_or_system=method_or_system),
                 all_arms={a: metrics(ranks, comparable, a) for a in arms},
                 numeric_arms={a: metrics(ranks, numeric, a) for a in arms},
                 profile=dict(has_numeric=sum(r["numeric_examples_possible"] for r in audit.values()),
                              has_cotests=sum(bool(r["common_test_names"]) for r in audit.values()),
                              has_candidates=sum(bool(row["summary"]) for row in ranks.values())),
                 sources=dict(baseline=sha(baseline / "locked.json"), local=sha(local / "locked.json"),
                     reference=REF_SHA, definitions=sha(RUN/"audit/reference_definitions.json"),
                     evaluator=sha(Path(__file__))))
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    table(dest / "逐项对照.csv", comparisons, comparisons[0])
    write(dest / "metrics.json", stats)
    write(dest / "locked.json", {"sha256": {p.name: sha(p) for p in dest.iterdir()}})
    verify(dest)
    return stats


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="包含 baseline 和 local_rank 的目录")
    p = parser.parse_args().root
    print(score(p / "baseline", p / "local_rank", p / "comparison"))
