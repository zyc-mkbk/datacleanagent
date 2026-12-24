"""Local active disease graph, independent of patient data and coding systems."""

from collections import defaultdict
import hashlib
import json
from pathlib import Path
import re
import tempfile

import httpx

ROOT = Path(__file__).resolve().parent

VERSION = "2026-12-01"
URL = f"https://github.com/monarch-initiative/mondo/releases/download/v{VERSION}/mondo.json"
SHA256 = "dbd44dd0fa449bb854f155ad61f52e6d289ad086d47a806c915979813d671030"
FILE = ROOT / ".local/mondo.json"
BASE = "http://purl.obolibrary.org/obo/"
GRAPH = BASE + "mondo.owl"
RELEASE = BASE + f"mondo/releases/{VERSION}/mondo.owl"
DISEASE = "MONDO:0000001"
PAGE_SIZE = 12
RELATIONS = ("parents", "children", "synonyms", "identifiers")
ID_PREFIXES = ("ICD10CM:", "ICD9:", "ICD9CM:", "ICD10WHO:", "DOID:", "OMIM:", "Orphanet:", "MEDGEN:")


def prepare():
    """Only the setup command has network access to fetch the ontology."""
    if FILE.exists():
        read_snapshot()
        return FILE
    FILE.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=FILE.parent, delete=False) as tmp:
        path = Path(tmp.name)
    try:
        with httpx.stream("GET", URL, follow_redirects=True, timeout=90, trust_env=False) as r:
            r.raise_for_status()
            with path.open("wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
                    if f.tell() > 130_000_000:
                        raise ValueError("MONDO 文件大小异常")
        read_snapshot(path)
        path.replace(FILE)
    finally:
        path.unlink(missing_ok=True)
    return FILE


def read_snapshot(path=None):
    path = path or FILE
    if not path.is_file():
        raise ValueError("请先运行 ./dataclean mondo --prepare 下载 MONDO")
    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != SHA256:
        raise ValueError("MONDO 文件与固定发布版本不符，拒绝使用")
    graph = json.loads(raw)["graphs"][0]
    if graph["id"] != GRAPH or graph["meta"]["version"] != RELEASE:
        raise ValueError("MONDO 版本不匹配")
    return graph


def curie(uri):
    key = uri[len(BASE) :] if uri.startswith(BASE) else ""
    return key.replace("_", ":") if re.fullmatch(r"MONDO_[0-9]{7}", key) else ""


def norm(label):
    return " ".join(label.casefold().split())


class Mondo:
    def __init__(self, graph):
        self.terms, self.labels = {}, defaultdict(dict)
        self.parents, self.children = defaultdict(set), defaultdict(set)
        active = {
            curie(n["id"]): n
            for n in graph["nodes"]
            if n.get("type") == "CLASS"
            and curie(n["id"])
            and n.get("lbl")
            and not n.get("meta", {}).get("deprecated")
        }
        if DISEASE not in active:
            raise ValueError("MONDO 快照缺少活动疾病根节点")
        for edge in graph["edges"]:
            if edge["pred"] != "is_a":
                continue
            child, parent = curie(edge["sub"]), curie(edge["obj"])
            if child in active and parent in active and child != parent:
                self.parents[child].add(parent)
                self.children[parent].add(child)
        # Keep only descendants of disease. In particular do not suggest the generic root.
        todo, self.diseases = [DISEASE], set()
        while todo:
            node = todo.pop()
            if node not in self.diseases:
                self.diseases.add(node)
                todo.extend(self.children.get(node, ()))
        for mid in self.diseases:
            n = active[mid]
            meta, title = n.get("meta", {}), n["lbl"]
            aliases = sorted(
                {
                    s["val"]
                    for s in meta.get("synonyms", [])
                    if s.get("pred") == "hasExactSynonym" and s.get("val")
                }
            )
            refs = sorted(
                {x["val"] for x in meta.get("xrefs", []) if x.get("val", "").startswith(ID_PREFIXES)}
            )
            self.terms[mid] = dict(
                name=title,
                definition=meta.get("definition", {}).get("val", ""),
                synonyms=aliases,
                identifiers=refs,
            )
            if mid == DISEASE:
                continue
            for alias in aliases:
                self.labels[norm(alias)][mid] = "exact_synonym"
            self.labels[norm(title)][mid] = "label"

    def page(self, mid, kind, page=0):
        if mid not in self.terms or kind not in RELATIONS or type(page) is not int or page < 0:
            raise ValueError("invalid_query")
        if kind in ("parents", "children"):
            edges = self.parents if kind == "parents" else self.children
            ids = sorted(edges.get(mid, set()) & self.diseases)
            rows = [dict(id=key, name=self.terms[key]["name"]) for key in ids]
        else:
            rows = self.terms[mid][kind]
        start = page * PAGE_SIZE
        if page and start >= len(rows):
            raise ValueError("page_out_of_range")
        return dict(
            page=page,
            total=len(rows),
            more=len(rows) > start + PAGE_SIZE,
            rows=rows[start : start + PAGE_SIZE],
        )
