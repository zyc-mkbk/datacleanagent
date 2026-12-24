"""Offline sensitivity check. Rerank a frozen public candidate set; never change an Agent decision."""

import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from agent import digest, frozen_selection
from lab_table import LabTable, MIN_ADMISSIONS, CONTEXT_LIMIT, read_columns
from report import RUN, read, verify, write
from main import UNITS

REVISION = "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"
MODEL_DIR = Path.home() / ".cache/huggingface/hub/models--Qwen--Qwen3-Embedding-0.6B/snapshots" / REVISION
SEEDS = (11, 23, 37, 53, 71)
SAMPLE_SIZE = 8
TASK = "Given a local laboratory test, retrieve the equivalent standardized LOINC observation name."


def offline():
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1",
                      TOKENIZERS_PARALLELISM="false")
    def deny(event, args):
        if event in {"socket.connect", "socket.getaddrinfo", "socket.sendto", "socket.sendmsg"}:
            raise RuntimeError("Offline experiment refuses network access")
    sys.addaudithook(deny)


def candidate_pool(path):
    """Only pre-lock search responses. Do not supplement with later audits or knowledge of the answer."""
    by_code = {}
    for hits in read(path)["searches"].values():
        for r in hits:
            if r["status"] == "ACTIVE":
                by_code.setdefault(r["code"], r["name"])
    return by_code


def context_queries(data, source, sample, events):
    key = sample["project"]["item"]
    tag = data.project(key)
    unit_rows = data.read(key, "labs.csv")
    units = [u["valueuom"] for u in unit_rows if u["valueuom"] not in ("", "[unknown]")]
    if sorted(units) != sorted(sample["context"]["units"]) or any(
        tag[f] != sample["project"][f] for f in ("label", "fluid", "category")
    ) or len(events) != sample["rows"]:
        raise ValueError("固定摘要与当前检验表不一致")
    names = {(x["fluid"], x["category"]) for x in data.read(key, "d_labitems.csv") if not x["target"]}
    if names != {(x["fluid"], x["category"]) for x in sample["context"]["namesakes"]}:
        raise ValueError("同名项目不一致")
    co = data.read(key, "co_tests.csv")
    base = dict(label=tag["label"], fluid=tag["fluid"], category=tag["category"],
                unit=sample["project"]["unit"], **sample["context"])
    # Recreate exactly the user-visible fields. The model never sees task numbers or IDs.
    allowed = ("label", "fluid", "category", "unit", "units", "unit_missing", "unrecognized_unit",
               "related_categories", "namesakes")
    payload = {k: base[k] for k in allowed if k in base}
    payload["namesakes"] = [dict(fluid=f, category=c) for f, c in sorted(names)]
    prefix = f"Instruct: {TASK}\nQuery:" + json.dumps(payload, ensure_ascii=False)
    queries = {"summary": prefix, "cotests": prefix + "\nCommon co-tests: " + ", ".join(x["label"] for x in co)
               if co else prefix}
    for seed in SEEDS:
        # Draw real value/unit pairs locally. No row IDs, dates, free text, admission keys, or raw output files.
        draw = events.sample(n=min(SAMPLE_SIZE, len(events)), random_state=seed)
        examples = []
        for val, unit in draw[["valuenum", "valueuom"]].itertuples(index=False, name=None):
            value = val if pd.notna(val) else "missing"
            examples.append(f"{value} {unit if unit in UNITS else ''}".strip())
        queries[f"rows_{seed}"] = prefix + "\nObserved results: " + ", ".join(examples)
    return queries, dict(item=key, units_agree=True, same_names_agree=True,
                         common_test_names=[r["label"] for r in co],
                         n_candidates=len(source), numeric_examples_possible=bool(events.valuenum.notna().any()))


def encode(texts):
    import torch
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False,
                                               padding_side="left")
    model = AutoModel.from_pretrained(MODEL_DIR, local_files_only=True, trust_remote_code=False,
                                     dtype=torch.float32, use_safetensors=True).eval()
    vectors = []
    torch.set_num_threads(min(5, torch.get_num_threads()))
    with torch.inference_mode():
        for start in range(0, len(texts), 12):
            inputs = tokenizer(texts[start:start+12], padding=True, return_tensors="pt")
            encoded = model(**inputs, use_cache=False).last_hidden_state[:, -1]
            if not torch.isfinite(encoded).all():
                raise ValueError("本地向量无效")
            vectors.append(torch.nn.functional.normalize(encoded, p=2, dim=1))
            if start % 96 == 0:
                print("本机向量计算", min(start+12, len(texts)), "/", len(texts), flush=True)
    return torch.cat(vectors).numpy()


def experiment(dest):
    verify(RUN)
    data = LabTable.k29()
    fixed = frozen_selection()["pilot"]
    frame = read_columns(data.labs, ["itemid", "valuenum", "valueuom"])
    frame = frame[frame.itemid.isin([s["itemid"] for s in fixed])].copy()
    frame.valueuom = frame.valueuom.str.strip()
    frame.valuenum = pd.to_numeric(frame.valuenum, errors="coerce").replace([float("inf"), -float("inf")], float("nan"))
    groups = frame.groupby("itemid")
    jobs, audit = {}, []
    for sample in fixed:
        key = sample["project"]["item"]
        pool = candidate_pool(RUN / "evidence" / f"{key}.json")
        queries, details = context_queries(data, pool, sample, groups.get_group(sample["itemid"]))
        jobs[key] = (pool, queries)
        audit.append(details)
    print("查表成功", len(jobs), "项。只在内存处理数值。", flush=True)
    # Sort by length to reduce padding. Do not write inputs, embeddings, scores or row values.
    texts = sorted({t for pool, queries in jobs.values() for t in [*pool.values(), *queries.values()]},
                   key=lambda t: (len(t), t))
    vectors = dict(zip(texts, encode(texts)))
    rankings = {}
    for key, (pool, queries) in jobs.items():
        rankings[key] = {
            arm: sorted(pool, key=lambda code: -float(vectors[query] @ vectors[pool[code]]))
            for arm, query in queries.items()
        }
    data.verify_sources()
    verify(RUN)
    dest.mkdir(mode=0o700, parents=True, exist_ok=False)
    write(dest / "rankings.json", rankings)
    write(dest / "audit.json", audit)
    write(dest / "protocol.json", dict(local_model="Qwen3-Embedding-0.6B", revision=REVISION, cpu="float32",
          model_sha256=digest(MODEL_DIR / "model.safetensors"), seeds=SEEDS, n_sample=SAMPLE_SIZE,
          source=data.source, archive_sha256=digest(RUN / "locked.json"), task=TASK,
          co_min_admissions=MIN_ADMISSIONS, co_limit=CONTEXT_LIMIT, reference_seen=False,
          hashes={p.name: digest(p) for p in [Path(__file__), Path(__file__).with_name("lab_table.py")]}))
    write(dest / "locked.json", {"sha256": {p.name: digest(p) for p in dest.glob("*.json")}})
    verify(dest)
    print("已锁定无参考答案的候选排序", dest, flush=True)


if __name__ == "__main__":
    os.umask(0o077)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    offline()
    experiment(parser.parse_args().dest)
