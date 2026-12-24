"""Public US diagnosis vocabularies, downloaded independently of any clinical cohort."""

from hashlib import sha256
import io
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
import zipfile

import httpx

ROOT = Path(__file__).resolve().parent / ".local"
NLM = "https://clinicaltables.nlm.nih.gov/api/icd9cm_dx/v3/search"
CDC = "https://ftp.cdc.gov/pub/health_statistics/nchs/publications/ICD10CM/2026/icd10cm-Code%20Descriptions-2026.zip"
CDC_HASH = "a852eb91b3344ae38476e63816976ee1eeb94dcced7151118324f060e8499f88"
SOURCES = {
    "9": (
        "ICD-9-CM",
        "CMS version 32",
        NLM,
        14567,
        "4ebefe5d78da18de48c4bc7b54d990368f2d9f3b3d9a9bf062cdc7ee94a6ceb0",
    ),
    "10": (
        "ICD-10-CM",
        "CDC FY2026 October edition",
        CDC,
        98186,
        "9c07183d4c058400fd03ac7721d5d329aba7513b893d0ead04cc894de032ea05",
    ),
}


def download9(client):
    # Public prefix pages only. No clinical term is ever used to prepare the dictionary.
    rows = {}
    for prefix in "0123456789EV":
        offset, total = 0, 1
        while offset < total:
            params = dict(
                terms=prefix, sf="code", df="code,code_dotted,long_name", offset=offset, count=500
            )
            response = client.get(NLM, params=params)
            response.raise_for_status()
            total, _, _, entries, *_ = response.json()
            if not entries or total > 7500:
                raise ValueError("NLM 码表分页不完整")
            for code, dotted, label in entries:
                if code in rows or code != dotted.replace(".", "") or not code.startswith(prefix):
                    raise ValueError("NLM 编码分页重叠或返回了错误码")
                rows[code] = [dotted, label.strip()]
            offset += len(entries)
    return rows


def download10(client):
    response = client.get(CDC)
    response.raise_for_status()
    if sha256(response.content).hexdigest() != CDC_HASH:
        raise ValueError("CDC 码表版本已变更，请核查")
    with zipfile.ZipFile(io.BytesIO(response.content)) as archive:
        data = archive.read("icd10cm-order-2026.txt").decode("cp1252")
    rows = {}
    for line in data.splitlines():
        code, title = line[6:13].strip(), line[77:].strip()
        dotted = code[:3] + "." + code[3:] if len(code) > 3 else code
        rows[code] = [dotted, title, line[14] == "1"]
    return rows


def load(version, *, prepare=False):
    system, _, _, count, expected = SOURCES[version]
    path = ROOT / f"diagnoses_{version}.json"
    if not path.is_file():
        if not prepare:
            raise ValueError("请先运行 ./dataclean icd --prepare 初始化独立码表")
        with httpx.Client(
            timeout=45,
            trust_env=False,
            follow_redirects=True,
            transport=httpx.HTTPTransport(retries=2, trust_env=False),
        ) as client:
            rows = (download9 if version == "9" else download10)(client)
        data = json.dumps(rows, sort_keys=True, separators=(",", ":")).encode()
        if len(rows) != count or sha256(data).hexdigest() != expected:
            raise ValueError(f"{system} 字典不完整或版本改变")
        path.parent.mkdir(exist_ok=True, parents=True, mode=0o700)
        with NamedTemporaryFile(dir=path.parent, delete=False) as f:
            f.write(data)
        Path(f.name).replace(path)
    data = path.read_bytes()
    if sha256(data).hexdigest() != expected:
        raise ValueError(f"本机 {system} 码表校验失败")
    return json.loads(data)


def prepare():
    return {info[0]: len(load(v, prepare=True)) for v, info in SOURCES.items()}
