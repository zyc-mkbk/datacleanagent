"""Pinned FY2018 diagnosis GEM. Only the 9 -> 10 file is used, even for inverse lookups."""

from collections import defaultdict
import csv
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from zipfile import ZipFile

from .connector import ICD, code_key, coding_version
from .sources import ROOT, SOURCES

CDC = "https://ftp.cdc.gov/pub/health_statistics/nchs/Publications/ICD10CM/2018/"
GEM = "2018_I9gem.txt"
TITLES = "2018-ICD-10-CM-Codes-File.zip"
FILES = {
    GEM: "44f4079c698efa2c0a8cc159f70075cf6cf23277fdd35ae3416b2bc516652ce3",
    TITLES: "10d02dc4e703d389ec324a7563501357b78aaa0f733df9936e852cbbdcd4efbe",
}
LEGACY = "6612a7b59ffe52bbbe5720a20d4b0a24261831cca8b3ecba184d5c1e6aa78e89"
REPO = "https://github.com/healthylaife/MIMIC-IV-Data-Pipeline/blob/"
COMMIT = "355acab29c475d70fe8a2f3e64956de6afc97fa6"


def _verified(name, data):
    if sha256(data).hexdigest() != FILES[name]:
        raise ValueError(f"{name} 与固定的 CDC FY2018 文件不符")
    return data


def prepare_gem(source=None):
    """Explicit setup only. A supplied local directory disables all downloads."""
    ROOT.mkdir(mode=0o700, parents=True, exist_ok=True)
    for name in FILES:
        dest = ROOT / name
        if dest.is_file():
            _verified(name, dest.read_bytes())
            continue
        if source is not None:
            data = (Path(source) / name).read_bytes()
        else:
            import httpx

            resp = httpx.get(CDC + name, timeout=60, trust_env=False, follow_redirects=True)
            resp.raise_for_status()
            data = resp.content
        _verified(name, data)
        with NamedTemporaryFile(dir=ROOT, delete=False) as stream:
            stream.write(data)
        Path(stream.name).replace(dest)
    return FILES.copy()


def provenance():
    return {
        "direction": "ICD-9-CM -> ICD-10-CM",
        "edition": "FY2018 diagnosis GEM",
        "guide": CDC + "GemsTechDoc_2018.pdf",
        "files": {name: {"url": CDC + name, "sha256": digest} for name, digest in FILES.items()},
        "dictionaries": {
            info[0]: {"edition": info[1], "url": info[2], "sha256": info[4]}
            for info in SOURCES.values()
        },
    }


def decode_flags(raw):
    if not re.fullmatch(r"[01]{3}[0-9]{2}", raw):
        raise ValueError("无效的 GEM flags")
    approximate, no_map, combo, scenario, choice = map(int, raw)
    if (combo and (no_map or not scenario or not choice)) or (not combo and (scenario or choice)):
        raise ValueError("GEM 组合标志与情景或选择列表冲突")
    return dict(flags=raw, approximate=bool(approximate), no_map=bool(no_map),
                combination=bool(combo), scenario=scenario, choice_list=choice)


def _read(name):
    path = ROOT / name
    if not path.is_file():
        raise ValueError("缺少 FY2018 资料，请先运行 ./dataclean icd --cohort prepare")
    return _verified(name, path.read_bytes())


def _rows():
    for line in _read(GEM).decode("ascii").splitlines():
        source, target, flags = line.split()
        yield source, target, flags


def _dotted(code):
    return code[:3] + "." + code[3:] if len(code) > 3 else code


class DiagnosisGEM:
    """Local codebooks and historical 9 → 10 candidate groups. Never infer an inverse mapping."""

    def __init__(self):
        self.icd = ICD()
        with ZipFile(BytesIO(_read(TITLES))) as z:
            lines = z.read("icd10cm_codes_2018.txt").decode("cp1252").splitlines()
        self.titles = dict(line.split(None, 1) for line in lines if line.strip())
        self.forward = defaultdict(list)
        self.inverse = defaultdict(set)
        for number, (source, target, flags) in enumerate(_rows(), 1):
            edge = decode_flags(flags)
            if edge["no_map"] != (target == "NoDx") or source not in self.icd.books["9"]:
                raise ValueError("诊断映射与来源不一致")
            if not edge["no_map"]:
                self.inverse[target].add(source)
                current = self.icd.books["10"].get(target)
                edge.update(target=_dotted(target), title_fy2018=self.titles[target],
                            current_kind="absent" if not current else "diagnosis" if current[2] else "heading",
                            current_title=current[1] if current else None)
            else:
                edge.update(target=None)
            self.forward[source].append(dict(line=number, **edge))

    def entry(self, version, code):
        version = coding_version(version)
        key = code_key(version, code)
        row = self.icd.books[version].get(key)
        if row:
            kind = "diagnosis" if version == "9" or row[2] else "heading"
            return dict(code=row[0], version=version, title=row[1], kind=kind)
        if version == "10" and key in self.titles:
            return dict(code=_dotted(key), version=version, title=self.titles[key], kind="historical")
        return dict(code=key, version=version, title=None, kind="not_found")

    def _group(self, source):
        # Rows sharing a scenario and choice list are alternatives, never a single flat OR.
        items = self.forward[source]
        scenarios = {}
        for e in items:
            if e["combination"]:
                lists = scenarios.setdefault(str(e["scenario"]), {})
                lists.setdefault(str(e["choice_list"]), []).append(e["line"])
        return dict(source=self.entry("9", source), entries=items, scenarios=scenarios,
                    multiple_targets=len({e["target"] for e in items if e["target"]}) > 1)

    def lookup(self, version, code):
        term = self.entry(version, code)
        key = term["code"].replace(".", "")
        reverse = term["version"] == "10"
        groups = []
        if term["kind"] == "not_found":
            status = "not_found"
        elif reverse:
            # Include the other choices for each source so context is not silently lost.
            groups = [self._group(source) for source in sorted(self.inverse.get(key, ()))]
            for group in groups:
                group["reverse_hit_lines"] = [
                    e["line"] for e in group["entries"] if e["target"] == term["code"]
                ]
            status = "reverse_candidates" if groups else "no_reverse_hit"
        elif key not in self.forward:
            status = "missing_mapping"
        else:
            groups = [self._group(key)]
            status = "no_map" if all(e["no_map"] for e in groups[0]["entries"]) else "forward_candidates"
        return dict(query=term, direction="reverse_index" if reverse else "forward",
                    status=status, groups=groups, provenance=provenance())


def compare_legacy(path):
    """Diagnostic audit only. Never use the legacy file to create or reject candidates."""
    data = Path(path).read_bytes()
    if sha256(data).hexdigest() != LEGACY:
        raise ValueError("旧项目文件与已核验的提交不符")
    rows = list(csv.DictReader(StringIO(data.decode("ascii")), delimiter="\t", quoting=csv.QUOTE_NONE))
    old = {(r["icd9cm"], r["icd10cm"], r["flags"]) for r in rows}
    official = set(_rows())
    missing = official - old
    extra = old - official
    def by_source(edges):
        return {s for s, _, _ in edges}

    return {
        "legacy": {"url": REPO + COMMIT + "/utils/mappings/ICD9_to_ICD10_mapping.txt",
                   "sha256": LEGACY, "rows": len(rows), "unique_triples": len(old),
                   "unique_sources": len(by_source(old)),
                   "display_field_disagrees": sum(r["diagnosis_code"].replace(".", "") != r["icd9cm"]
                                                   for r in rows)},
        "official": dict(provenance()["files"][GEM], unique_triples=len(official),
                         unique_sources=len(by_source(official))),
        "common": len(old & official), "official_only": len(missing),
        "missing_sources": len(by_source(official) - by_source(old)),
        "legacy_only": sorted(extra),
        "missing_by_prefix": {prefix: sorted(t for t in missing if t[0].startswith(prefix))
                              for prefix in ("530", "534", "535")},
    }
