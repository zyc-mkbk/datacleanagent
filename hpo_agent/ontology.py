"""Pinned local HPO snapshot. Clinical-note sessions never need an HTTP terminology client."""
from collections import defaultdict
import hashlib
from pathlib import Path
import re

from .jax import CODE, normalize

OBO = Path(__file__).resolve().parent / ".local/hp.obo"
OBO_SHA = "af1b95a96840e915d9560005d736443c106d3fc6274f1e88b4536e8089ea53b4"
RELEASE = "hp/releases/2026-12-09"


class Ontology:
    """Only active names and EXACT synonyms. Do not promote related or abbreviated terms."""

    def __init__(self, path=OBO):
        data = path.read_bytes()
        self.sha = hashlib.sha256(data).hexdigest()
        if self.sha != OBO_SHA or ("data-version: " + RELEASE + "\n").encode() not in data[:500]:
            raise ValueError("本机 HPO 本体与指定版本不符")
        self.terms, self.names = {}, defaultdict(set)
        self.parents, self.children = defaultdict(set), defaultdict(set)
        for block in data.decode().split("\n[Term]\n")[1:]:
            block = block.split("\n\n", 1)[0]
            if "\nis_obsolete: true" in block:
                continue
            fields = defaultdict(list)
            for line in block.splitlines():
                key, _, value = line.partition(": ")
                fields[key].append(value)
            code, name = fields["id"][0], fields["name"][0]
            if not CODE.fullmatch(code):
                continue
            synonyms = [m[1] for s in fields["synonym"]
                        if (m := re.match(r'"([^"]+)" EXACT (?!abbreviation|obsolete_synonym)', s))]
            definition = (fields["def"] or ['""'])[0].split('" [', 1)[0].strip('"')
            self.terms[code] = dict(id=code, name=name, definition=definition, synonyms=synonyms)
            for text in [name, *synonyms]:
                self.names[normalize(text)].add(code)
            for parent in fields["is_a"]:
                parent = parent.split()[0]
                self.parents[code].add(parent)
                self.children[parent].add(code)

    def fetch(self, action, code, label):
        if action == "search":
            ids = sorted(self.names.get(normalize(label), ()))
            return dict(terms=[self.terms[k] for k in ids[:10]], totalCount=len(ids))
        if action == "detail":
            return self.terms[code]
        if action == "ancestors":
            seen, todo = set(), [code]
            while todo:
                more = self.parents[todo.pop()] - seen
                seen.update(more)
                todo.extend(more)
        else:
            seen = {"parents": self.parents, "children": self.children}[action][code]
        return [dict(id=k, name=self.terms[k]["name"]) for k in sorted(seen) if k in self.terms]
