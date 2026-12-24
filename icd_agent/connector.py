"""Public ICD-9-CM and ICD-10-CM diagnoses. No patient files or ontology needed."""

from collections import defaultdict

from .codes import code_key, coding_version
from .sources import SOURCES, load


def normalize(name):
    return " ".join(name.casefold().split())


class ICD:
    def __init__(self, version=None):
        versions = [str(version)] if version is not None else list(SOURCES)
        if any(v not in SOURCES for v in versions):
            raise ValueError("请选择 ICD-9-CM 或 ICD-10-CM")
        self.version = {SOURCES[v][0]: SOURCES[v][1] for v in versions}
        self.source = {SOURCES[v][0]: SOURCES[v][2] for v in versions}
        self.books = {v: load(v) for v in versions}
        self.names = None
        self._sorted = {}

    def name_index(self):
        if self.names is None:
            self.names = defaultdict(list)
            for version, book in self.books.items():
                for code, row in book.items():
                    self.names[normalize(row[1])].append((version, code))
        return self.names

    async def find(self, term):
        # Accept only the source's actual decimal placement and undotted spelling.
        term_upper = term.upper()
        simple = term_upper.replace(".", "")
        hits = [
            (v, simple)
            for v, book in self.books.items()
            if simple in book and term_upper in {simple, book[simple][0]}
        ]
        method = "identifier" if hits else "label"
        if not hits and " " not in term and any(c.isdigit() for c in term):
            return []
        if not hits:
            hits = self.name_index().get(normalize(term), [])
        entries = []
        for v, code in hits:
            row = self.books[v][code]
            record = dict(id=row[0], name=row[1], system=SOURCES[v][0], match=method)
            if v == "10":
                record["kind"] = "diagnosis" if row[2] else "heading"
            entries.append(record)
        return entries

    async def related(self, entry):
        # The CDC tabular-order file explicitly lists levels including category headings.
        if entry["system"] != "ICD-10-CM":
            return {}
        code = entry["id"].replace(".", "")
        category = self.books["10"].get(code[:3])
        if len(code) <= 3 or not category or category[2]:
            return {}
        return {"category": {"id": category[0], "name": category[1]}}

    def diagnoses_by_prefix(self, version, prefix):
        """Return assignable diagnoses only. Exact find() never falls back to a prefix."""
        version = coding_version(version)
        if version not in self.books:
            raise ValueError("该版本的 ICD 字典未加载")
        stem = code_key(version, prefix, allow_prefix=True).rstrip("*")
        if version not in self._sorted:
            self._sorted[version] = sorted(self.books[version].items())
        return [
            {"id": row[0], "name": row[1], "system": SOURCES[version][0], "kind": "diagnosis"}
            for key, row in self._sorted[version]
            if key.startswith(stem) and (version == "9" or row[2])
        ]
