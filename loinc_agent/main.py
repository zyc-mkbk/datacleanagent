"""Independent, read-only K29 laboratory terminology pilot."""

import argparse
import asyncio
import json
import logging
import os
from datetime import datetime, timezone
from time import monotonic

import httpx

if __package__:
    from .agent import MODEL, OUT, ROOT, SOURCES, decide, digest, minimax, save
    from .tools import Loinc, LookupErrorLOINC, credentials
else:
    from agent import MODEL, OUT, ROOT, SOURCES, decide, digest, minimax, save
    from tools import Loinc, LookupErrorLOINC, credentials


from lib.terminology.k29 import LABS, DICTIONARY

UNITS = set("""#/hpf #/lpf #/uL % +/- /hpf BU GPL IU/L IU/mL K/uL L/min MPL N/A Pos/Neg Ratio Score
U U/L U/g/Hb U/mL fL g/dL hrs m/uL mEq/L mIU/mL mL mL/min mL/min/1.73m2 mOsm/kg mg/24hr
mg/L mg/dL mg/g mg/mg min mm/hr mmol/L ng/dL ng/mL nmol/L pg pg/mL sec uIU/mL ug/dL ug/mL
umol/L units""".split()) | {"mm Hg", "ng/mL FEU", "log10 IU/mL", "log10 cop/mL", "log10 copies/mL"}


def shortlist(meta):
    """Frequency ranks within strata. Take five same-name pairs with distinct profiles."""
    meta = meta.sort_index().sort_values("n", ascending=False, kind="stable")
    unique = meta[~meta.label.duplicated(False)]
    usable = unique[(unique.label.str.len() > 1) & unique.category.ne("") & unique.fluid.ne("")]
    common = usable[(usable.k == 1) & usable.has_unit].head(10)
    mixed = usable[usable.k > 1].head(5)
    empty = usable[~usable.has_unit].head(5)
    pairs = []
    for _, group in meta.groupby("label"):
        pair = group.drop_duplicates(["fluid", "category"]).head(2)
        if len(pair) == 2:
            pairs.append((-int(pair.n.min()), tuple(pair.index)))
    paired = [i for _, pair in sorted(pairs)[:5] for i in pair]
    groups = {"常见": list(common.index), "同名": paired, "单位": [*mixed.index, *empty.index]}
    if any(len(ids) != 10 for ids in groups.values()):
        raise ValueError("无法选满三个互斥的 10 项分组")
    return [(str(i), group) for group, ids in groups.items() for i in ids]


def prepare(labs=LABS, dictionary=DICTIONARY):
    import pandas as pd

    def read(path, cols):
        return pd.read_csv(path, usecols=cols.split(), keep_default_na=False, dtype=str)

    terms = read(dictionary, "itemid label fluid category").set_index("itemid", verify_integrity=True)
    raw = read(labs, "itemid valueuom")
    raw.valueuom = raw.valueuom.str.strip()
    units = raw.groupby("itemid").valueuom.value_counts()
    meta = raw.groupby("itemid").valueuom.agg(n="size", k="nunique", has_unit="max").join(terms)
    meta.has_unit = meta.has_unit.ne("")
    if meta.isna().any().any():
        raise ValueError("检验字典未完整覆盖本地项目")
    chosen = shortlist(meta)
    del raw
    # Only local grouping needs the admission and timestamp. Never load patient results.
    events = read(labs, "hadm_id charttime itemid")
    keys = ["hadm_id", "charttime"]
    events = events[events.hadm_id.str.fullmatch(r"[1-9]\d*(?:\.0)?") &
                    pd.to_datetime(events.charttime, errors="coerce", format="mixed").notna()]
    events = events.drop_duplicates().set_index(keys)
    selected = events[events.itemid.isin(dict(chosen))]
    events = events[events.index.isin(selected.index)]
    items = []
    for number, (local_id, group) in enumerate(chosen, 1):
        row = meta.loc[local_id]
        totals = {u: int(n) for u, n in units.loc[local_id].items()}
        safe = [u for u in totals if u in UNITS]
        mates = meta[meta.label.eq(row.label)].drop(index=local_id)
        same_time = events.loc[selected.index[selected.itemid.eq(local_id)], "itemid"]
        categories = same_time[same_time != local_id].map(meta.category).value_counts()
        project = dict(item=f"T{number:02d}", label=row.label, fluid=row.fluid, category=row.category,
                       unit=safe[0] if len(totals) == len(safe) == 1 else "",
                       ambiguous=bool(len(mates) or len(totals) != 1 or not safe))
        context = dict(units=safe, unit_missing=bool({"", "N/A"} & totals.keys()),
                       unrecognized_unit=bool(totals.keys()-UNITS-{""}),
                       namesakes=mates[["fluid", "category"]].drop_duplicates().to_dict("records"),
                       related_categories=list(categories.index[:3]))
        items.append(dict(itemid=local_id, group=group, rows=int(row.n), unit_counts=totals,
                          co_test_counts=categories.to_dict(), project=project, context=context))
    return {"records": int(meta.n.sum()), "items": len(meta), "pilot": items}


def adjudicate(lab, result):
    """Apply the strict pilot's existing evidence checks after the script run."""
    if result["api_errors"]:
        return "failed", result["api_errors"][0]
    if result.get("failure"):
        return "failed", result["failure"]
    answer = result["decision"]
    if not result["skill_read"] or not result["searches"] or not answer:
        return "failed", "缺少 Skill 读取、检索记录或结构化结论"
    if not any(s.get("exit_code") == 0 for s in result["scripts"]):
        return "failed", "没有成功执行脚本"
    if lab["project"]["ambiguous"] and not result["context_used"]:
        return "failed", "未执行必要的上下文补查"
    checked = result["definitions"]
    if answer["status"] != "mapped":
        if answer["status"] == "unmatched" and any(result["searches"].values()) and not checked:
            return "review", "检索有候选但未核对定义"
        return answer["status"], ""
    code = answer["code"]
    if not code or result["verified_code"] != code:
        return "review", "编码未经本项目的有效 FHIR 核对"
    detail = checked[code]
    if not all(detail.get(k) for k in ("COMPONENT", "PROPERTY", "SYSTEM", "TIME_ASPCT", "SCALE_TYP")):
        return "review", "官方定义缺少必要属性"
    blood = lab["project"]["fluid"] == "Blood"
    if blood and detail["SYSTEM"] in {"Ser", "Plas", "Ser/Plas", "BldA", "BldV"}:
        return "review", "本地仅标注 Blood，无法确认更具体的标本"
    if lab["context"].get("unrecognized_unit"):
        return "review", "存在无法识别的单位"
    if blood and detail["SYSTEM"] == "Bld" and any(
        d.get("SYSTEM") == "Ser/Plas" and d.get("STATUS") == "ACTIVE"
        and d.get("COMPONENT") == detail["COMPONENT"] and d.get("PROPERTY") == detail["PROPERTY"]
        for d in checked.values()
    ):
        return "review", "全血与血清或血浆均存在同成分同属性的候选，缺少标本依据"
    if answer["missing"].strip() not in {"", "无", "无。", "无需补充"}:
        return "review", "仍有待确认的信息"
    return "mapped", ""


async def align(model, api, lab):
    """Run the same native-tool Agent, then adapt its evidence to the locked report format."""
    start = monotonic()
    result = await decide(model, api.client, lab, audit=True, version=api.version)
    result["skill_read"] = any(c.get("openmed_read") for c in result["calls"])
    result["context_used"] = any(c.get("context_read") for c in result["calls"])
    # Preserve the original order, including blocked requests, for the script indices.
    events = result["api"]
    result["api_errors"] = [f"{e['action']}_{e.get('http', e['failure'])}" for e in events if "failure" in e]
    status, guard = adjudicate(lab, result)
    answer = result.pop("decision") or {}
    code = answer.get("code", "") if status == "mapped" else ""
    checked = result.pop("definitions")
    result.update(status=status, guard=guard, code=code, name=checked[code]["display"] if code else "",
                  checked=checked, usage=result.get("usage"),
                  proposal={k: answer[k] for k in ("status", "code")} if answer else None,
                  context=lab["context"] if result["context_used"] else None,
                  seconds=round(monotonic() - start, 2))
    for field in ("reason", "missing", "context_effect"):
        result[field] = answer.get(field, "")
    return result


async def smoke(model, api):
    # Entirely synthetic. No K29 rows, item IDs, existing annotations or expected codes.
    synthetic = {
        "project": dict(item="DEMO", label="Glucose", fluid="Blood", category="Chemistry",
                        unit="mg/dL", ambiguous=True),
        "context": dict(units=["mg/dL"], namesakes=[{"fluid": "Blood", "category": "Blood Gas"}],
                        related_categories=["Chemistry"], specimen_confirmed=False),
    }
    result = await align(model, api, synthetic)
    print(json.dumps({k: result[k] for k in ("status", "skill_read", "context_used", "calls",
                                           "guard", "usage", "seconds", "api_errors")}, ensure_ascii=False))
    if (result["status"] != "review" or result["code"] or not result["skill_read"]
            or not result["context_used"] or not result["checked"]):
        raise SystemExit("歧义样例未通过，请检查工具调用和核对记录。")
    return result


def select():
    source = {"labs": digest(LABS), "dictionary": digest(DICTIONARY)}
    path = OUT / "selection.json"
    sample = dict(**prepare(), source_sha256=source)
    if path.exists() and sample != json.loads(path.read_text(encoding="utf-8")):
        raise SystemExit("输入或选样发生变化，已保留原清单并停止。")
    if not path.exists():
        save(path, sample)
    # New installations can use the script CLI immediately after prepare.
    if not (OUT / "pilot/run.json").exists():
        checksum = OUT / "selection.sha256"
        current = digest(path)
        if checksum.exists() and checksum.read_text().strip() != current:
            raise SystemExit("选样清单校验失败。")
        if not checksum.exists():
            checksum.write_text(current + "\n", encoding="utf-8")
    print(f"已固定 {len(sample['pilot'])} 个项目，覆盖 {sum(x['rows'] for x in sample['pilot'])} 条记录。")
    return sample


def fingerprint():
    return {name: digest(ROOT / name) for name in ("output/selection.json", "main.py", *SOURCES)}


async def pilot(model, api, sample):
    root = OUT / "pilot"
    meta = root / "run.json"
    if (root / "locked.json").exists():
        raise SystemExit("首轮试验已经锁定，不重复调用。")
    if meta.exists():
        run = json.loads(meta.read_text(encoding="utf-8"))
        if run["sha256"] != fingerprint():
            raise SystemExit("程序或输入与本轮存档不一致，已停止。")
        api.version = run["version"]
    else:
        probe = await api.query("search", "glucose")
        if not probe:
            raise LookupErrorLOINC("empty_public_probe")
        await api.query("lookup", probe[0]["code"])
        save(meta, {"model": MODEL, "version": api.version, "sha256": fingerprint(),
                    "started_at": datetime.now(timezone.utc).isoformat(), "probe": api.events})
        api.cache.clear()
    for lab in sample["pilot"]:
        item = lab["project"]["item"]
        path = root / "evidence" / f"{item}.json"
        if path.exists():
            prev = json.loads(path.read_text(encoding="utf-8"))
            if prev["status"] != "failed":
                continue
            save(root / "attempts" / f"{item}-{digest(path)[:12]}.json", prev)
        result = await align(model, api, lab)
        save(path, result)
        print(item, result["status"], result["guard"], result["seconds"], "s", flush=True)
        if result["status"] == "failed" and any(x in result["guard"] for x in ("401", "403", "429")):
            raise SystemExit("接口认证或限流异常。已保存进度，停止后续请求。")
    print("30 项已处理，逐项结果保存在", root / "evidence")


async def online(command, sample=None):
    async with httpx.AsyncClient(auth=credentials(), timeout=30, follow_redirects=False,
                                 trust_env=False) as client:
        api = Loinc(client)
        model = minimax()
        try:
            if command == "smoke":
                save(OUT / "smoke.json", await smoke(model, api))
            else:
                await pilot(model, api, sample)
        except LookupErrorLOINC as exc:
            raise SystemExit("LOINC 接口校验未通过：" + str(exc)) from None
        finally:
            await model.client.close()


if __name__ == "__main__":
    os.umask(0o077)
    logging.getLogger("as").disabled = True
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["prepare", "smoke", "run"])
    action = parser.parse_args().command
    sample = None if action == "smoke" else select()
    if action != "prepare":
        asyncio.run(online(action, sample))
