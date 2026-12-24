"""Read only the versioned coding columns. Keep diagnoses and procedures distinct."""

from collections import Counter
import csv
from dataclasses import dataclass
import gzip
import json
from pathlib import Path
import re

from lib.terminology.runtime import digest
from lib.terminology.k29 import DICTIONARY, LABS, PINS

ROOT = Path(__file__).resolve().parent
OUTPUT = ROOT / "output"
DICTIONARIES = {
    "diagnoses": "a81065bf45ccf74f589bec855bbb0a07b5c014907b34ff76fe20583a2c87cc79",
    "procedures": "a2ac8afcb99fd16bce2e6c7ad445e3bd1dfd658e521823130ab08b66fdd3d6d4",
}
SYSTEMS = {
    ("diagnoses", "9"): "ICD-9-CM-DX",
    ("diagnoses", "10"): "ICD-10-CM",
    ("procedures", "9"): "ICD-9-CM-PROC",
    ("procedures", "10"): "ICD-10-PCS",
}
# Also accept valid decimal notation on manual input. No numeric conversion or zero padding.
SHAPES = {
    ("diagnoses", "9"): r"(?:[0-9]{3}|V[0-9]{2})(?:\.?[0-9]{1,2})?|E[0-9]{3}(?:\.?[0-9])?",
    ("diagnoses", "10"): r"[A-Z][0-9][A-Z0-9](?:\.?[A-Z0-9]{1,4})?",
    ("procedures", "9"): r"[0-9]{2}(?:\.?[0-9]{1,2})?",
    ("procedures", "10"): r"[0-9A-HJ-NP-Z]{7}",
}


def code_key(kind, version, code):
    code = code.strip().upper()
    if (kind, version) not in SHAPES or not re.fullmatch(SHAPES[kind, version], code):
        return ""
    return code.replace(".", "")


@dataclass(frozen=True)
class Item:
    key: str
    kind: str
    version: str
    code: str
    title: str
    count: int = 0

    @property
    def system(self):
        return SYSTEMS[self.kind, self.version]

    @property
    def is_diagnosis(self):
        return self.kind == "diagnoses"

    def visible(self):
        """Never include patient rows, sample IDs, local keys or counts in the model prompt."""
        return {"system": self.system, "code": self.code, "title": self.title}


# Public NLM Clinical Tables example, independent of the K29 files.
DEMO = Item("DEMO", "diagnoses", "10", "I4901", "Ventricular fibrillation")
DEMO_SOURCE = "https://clinicaltables.nlm.nih.gov/api/icd10cm/v3/search?terms=I49.01&sf=code&df=code,name"


def checked_rows(path, pin, columns):
    if not path.is_file() or digest(path) != pin:
        raise ValueError(f"未找到原定版本或文件已更改，请核对 {path.name}")
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if any((reader.fieldnames or []).count(c) != 1 for c in columns):
            raise ValueError(f"缺少必需列或列名重复 {path.name}")
        for row in reader:
            if None in row or any(row[c] is None for c in columns):
                raise ValueError(f"文件列数异常 {path.name}")
            yield tuple(row[c] for c in columns)
    if digest(path) != pin:
        raise ValueError(f"读取期间文件被改动 {path.name}")


def titles(kind):
    path = DICTIONARY.with_name(f"d_icd_{kind}.csv.gz")
    result = {}
    for version, code, label in checked_rows(
        path, DICTIONARIES[kind], ("icd_version", "icd_code", "long_title")
    ):
        if (version, code) in result:
            raise ValueError("同一 ICD 版本出现重复编码")
        result[version, code] = label
    return result


def manual(kind, version, codes):
    if not codes:
        raise ValueError("请给出 ICD 编码，或使用 --demo 运行内置示例")
    clean = [code_key(kind, version, c) for c in codes]
    if not all(clean) or len(clean) != len(set(clean)):
        raise ValueError("请检查编码格式、版本、类型及重复项，保留前导零")
    names = titles(kind)
    return [
        Item(f"C{n:04d}", kind, version, c, names.get((version, c), "")) for n, c in enumerate(clean, 1)
    ]


def k29():
    pins = json.loads(PINS.read_text(encoding="utf-8"))
    result = []
    for kind in DICTIONARIES:
        path = LABS.parent / f"{kind}.csv"
        rows = checked_rows(path, pins[path.name], ("icd_version", "icd_code"))
        counts = Counter(rows)
        names = titles(kind)
        for n, ((version, code), count) in enumerate(sorted(counts.items()), 1):
            if (kind, version) not in SYSTEMS or not code or code_key(kind, version, code) != code:
                raise ValueError(f"清洗表含无效编码格式，需要先复核 {path.name}")
            result.append(
                Item(
                    f"{kind[0].upper()}{n:04d}", kind, version, code, names.get((version, code), ""), count
                )
            )
    return result


def select(items, keys, pilot=False, all_items=False):
    if sum(map(bool, (keys, pilot, all_items))) != 1:
        raise ValueError("请指定一组项目代号、--pilot 或 --all")
    if all_items:
        return items
    if pilot:
        chosen = []
        for version in ("9", "10"):
            candidates = [x for x in items if x.is_diagnosis and x.version == version and x.title]
            chosen.extend(sorted(candidates, key=lambda x: (-x.count, x.code))[:15])
        return chosen
    index = {x.key: x for x in items}
    if len(set(keys)) != len(keys) or set(keys) - index.keys():
        raise ValueError("请使用索引中存在且不重复的项目代号")
    return [index[k] for k in keys]
