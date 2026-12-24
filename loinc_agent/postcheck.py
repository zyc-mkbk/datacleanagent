"""Independent checks after lock. No access to the model or the old cleaning system."""

import asyncio
import csv
import os

import httpx

if __package__:
    from .report import RUN, STATUS, read, sha, table, verify, write
    from .tools import CODE, Loinc, LookupErrorLOINC, credentials
else:
    from report import RUN, STATUS, read, sha, table, verify, write
    from tools import CODE, Loinc, LookupErrorLOINC, credentials

# Investigator-specified follow-up searches, never exposed to the Agent.
ALTERNATIVES = {"Length of Urine Collection": ["urine collection duration", "urine collection time"],
                "Intubated": ["intubation status", "intubation"]}
REFERENCE = RUN.parent.parent / ".local/mit-lcp-33b7cf4.csv"
REF_SHA = "0c7741d7a1808ec3eb77c9bebe8ebc9494cc5934bbee5f50a3c0d988d0ad4d0f"


async def supplementary(api, project, result):
    """Check whether a specimen qualifier hid a competing definition. Never edit the prediction."""
    label = project["label"]
    hits = result["searches"].get(label)
    if hits is None:
        hits = await api.query("search", label)
    detail = result["checked"][result["code"]]
    rivals = {}
    # Narrow check for a known ambiguity in broad local Blood labels.
    if project["fluid"] == "Blood" and detail["SYSTEM"] == "Bld":
        for hit in hits:
            name = hit["name"].casefold()
            if not ("serum" in name or "plasma" in name):
                continue
            if detail["COMPONENT"].casefold() not in name:
                continue
            other = result["checked"].get(hit["code"]) or await api.query("lookup", hit["code"])
            if (other.get("STATUS") == "ACTIVE" and other.get("SYSTEM") in {"Ser", "Plas", "Ser/Plas"}
                    and all(detail[k] == other.get(k) for k in ("COMPONENT", "PROPERTY", "TIME_ASPCT", "SCALE_TYP"))):
                rivals[hit["code"]] = other
    return {"original_code": result["code"], "searched_name_only": label in result["searches"],
            "name_only_candidates": hits, "specimen_alternatives": rivals}


async def audit():
    lock = verify(RUN)
    path = RUN / "audit" / "unqualified.json"
    if path.exists():
        existing = read(path)
        if existing["locked_at"] != lock["locked_at"]:
            raise ValueError("复查文件不属于本次锁定结果")
        return existing
    output, alternatives = {}, {}
    async with httpx.AsyncClient(auth=credentials(), timeout=30, trust_env=False, follow_redirects=False) as client:
        api = Loinc(client, version=read(RUN / "run.json")["version"])
        for item in read(RUN.parent / "selection.json")["pilot"]:
            p = item["project"]
            r = read(RUN / "evidence" / (p["item"] + ".json"))
            if r["status"] == "mapped":
                output[p["item"]] = await supplementary(api, p, r)
            if r["status"] == "unmatched":
                alternatives[p["item"]] = {q: await api.query("search", q)
                                            for q in ALTERNATIVES.get(p["label"], [])}
        result = dict(locked_at=lock["locked_at"], items=output, alternatives=alternatives, requests=api.events)
    verify(RUN)
    path.parent.mkdir(exist_ok=True)
    write(path, result)
    return result


def compare():
    """Offline only. Do not use the historical table as an answer key."""
    lock = verify(RUN)
    if sha(REFERENCE) != REF_SHA:
        raise ValueError("公开对照表与指定 MIT-LCP 版本不符")
    with REFERENCE.open(encoding="utf-8-sig", newline="") as f:
        ref = list(csv.DictReader(f))
    rows = []
    for lab in read(RUN.parent / "selection.json")["pilot"]:
        p = lab["project"]
        r = read(RUN / "evidence" / (p["item"] + ".json"))
        matches = [x for x in ref if x["itemid (omop_source_code)"] == lab["itemid"]
                   and all(x[k] == p[k] for k in ("label", "fluid", "category"))
                   and x["omop_vocabulary_id"] == "LOINC" and x["omop_standard_concept"] == "S"]
        if len(matches) != 1:
            raise ValueError("来源项目不唯一或字典不一致：" + p["item"])
        source = matches[0]
        ref_code = source["omop_concept_code"]
        present = bool(CODE.fullmatch(ref_code) and source["sssom_confidence"] != "0")
        hits = {hit["code"] for entries in r["searches"].values() for hit in entries}
        comparison = ("无可比较编码" if not present else "未采纳" if not r["code"]
                      else "一致" if r["code"] == ref_code else "不一致")
        rows.append(dict(编号=p["item"], 分组=lab["group"], itemid=lab["itemid"], 名称=p["label"],
                         标本=p["fluid"], 类别=p["category"], 首轮结论=STATUS[r["status"]],
                         模型建议=r["proposal"]["code"], 程序采纳=r["code"], 公开表编码=ref_code,
                         公开表名称=source["omop_concept_name"], 来源置信=source["sssom_confidence"] or "未填写",
                         来源数据=source["sssom_subject_source_version"], 来源词表=source["common_vocabulary_version"],
                         来源单位=source["valueuom"], 来源注释=source["sssom_comment"],
                         首轮候选包含=ref_code in hits if present else "",
                         首轮查过定义=ref_code in r["checked"] if present else "", 采纳编码比较=comparison))
    usable = [r for r in rows if r["采纳编码比较"] != "无可比较编码"]
    summary = dict(locked_at=lock["locked_at"], source_sha256=REF_SHA, comparable=len(usable),
                   retrieved=sum(r["首轮候选包含"] for r in usable), checked=sum(r["首轮查过定义"] for r in usable),
                   proposed=sum(bool(r["模型建议"]) for r in rows),
                   proposal_agreement=sum(r["模型建议"] == r["公开表编码"] for r in usable),
                   accepted_agreement=sum(r["采纳编码比较"] == "一致" for r in usable),
                   accepted_disagreement=sum(r["采纳编码比较"] == "不一致" for r in usable))
    verify(RUN)
    (RUN / "audit").mkdir(exist_ok=True)
    table(RUN / "audit/comparison.csv", rows, rows[0])
    write(RUN / "audit/comparison.json", summary)
    return summary


async def verify_definitions():
    """Reuse original checks; look up only the remaining public codes after the lock."""
    lock = verify(RUN)
    dest = RUN / "audit/reference_definitions.json"
    if dest.exists():
        data = read(dest)
        if data["locked_at"] != lock["locked_at"]:
            raise ValueError("公开表定义与本次锁定结果不对应")
        return data
    with (RUN / "audit/comparison.csv").open(encoding="utf-8-sig") as f:
        refs = list(csv.DictReader(f))
    details = {}
    async with httpx.AsyncClient(auth=credentials(), timeout=45, trust_env=False, follow_redirects=False) as client:
        api = Loinc(client, version=read(RUN / "run.json")["version"])
        for row in refs:
            tag, code = row["编号"], row["公开表编码"]
            if CODE.fullmatch(code):
                original = read(RUN / "evidence" / (tag + ".json"))["checked"]
                details[tag] = original.get(code) or await api.query("lookup", code)
        data = dict(locked_at=lock["locked_at"], version=api.version,
                    source="MIT-LCP public crosswalk, retrospective only", details=details, additional=api.events)
    write(dest, data)
    return data


if __name__ == "__main__":
    os.umask(0o077)
    try:
        data = asyncio.run(audit())
    except (FileNotFoundError, ValueError, LookupErrorLOINC) as exc:
        raise SystemExit(f"请先锁定并检查结果及官方接口。{exc}") from None
    print("复核项目数", len(data["items"]))
    print("存在同成分同属性的其他标本编码", [k for k, v in data["items"].items() if v["specimen_alternatives"]])
    if REFERENCE.exists():
        print("历史表核查", compare())
        print("复核过的公开表定义", len(asyncio.run(verify_definitions())["details"]))
