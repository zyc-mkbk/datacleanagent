"""Offline adapters for a caller-selected CSV column. No patient-level join or API."""

from collections import Counter
import csv
import gzip
from pathlib import Path

from . import Resource, available


def column_terms(path, column, *, split=None, leaf=None, version_column=None):
    opener = gzip.open if Path(path).suffix.lower() == ".gz" else open
    counts = Counter()
    stats = {"input_rows": 0, "empty_rows": 0, "multiple_rows": 0}
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        for key in (column, version_column):
            if key and (reader.fieldnames or []).count(key) != 1:
                raise ValueError("指定的字段缺失或重名")
        for row in reader:
            if None in row or row[column] is None:
                raise ValueError("CSV 列数不符")
            stats["input_rows"] += 1
            raw = row[column].strip()
            if leaf:
                raw = raw.rsplit(leaf, 1)[-1]
            values = [s.strip() for s in (raw.split(split) if split else [raw]) if s.strip()]
            if not values:
                stats["empty_rows"] += 1
                continue
            if len(values) > 1:
                stats["multiple_rows"] += 1
            version = None
            if version_column:
                version = (row[version_column] or "").strip()
                if version not in ("9", "10"):
                    raise ValueError("版本列应记录 9 或 10，无法确认版本时请先核对")
            counts.update((version, v) for v in values)
    if not counts:
        raise ValueError("所选列没有可查询内容")
    return counts, stats


async def run_csv(name, path, column, dest, *, relations=False, version=None, **fields):
    import json

    if available()[name].remote:
        raise ValueError("批量文件仅支持本地知识库。不能把表格发到远程服务")
    if (version or fields.get("version_column")) and name != "icd":
        raise ValueError("只有 ICD 需要指定版本")
    if version and fields.get("version_column"):
        raise ValueError("不能同时指定两个版本来源")
    terms, summary = column_terms(path, column, **fields)
    resources, statuses = {}, Counter()
    with (dest / "results.jsonl").open("x", encoding="utf-8") as out:
        for (v, term), n in terms.items():
            ver = v or version
            if ver not in resources:
                resources[ver] = Resource(name, **({"version": ver} if ver else {}))
            record = await resources[ver].query(term, relations=relations)
            record.update(occurrences=n)
            statuses[record["status"]] += 1
            out.write(json.dumps(record, ensure_ascii=False) + "\n")
    summary.update(
        resource=name,
        mode="local_csv",
        column=column,
        version=version,
        **fields,
        distinct_queries=len(terms),
        statuses=dict(statuses),
        model_requests=0,
        relations=relations,
    )
    return summary
