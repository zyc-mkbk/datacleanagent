"""Optional US ICD mapping evidence from the MONDO graph."""

import re
from collections import defaultdict
from mondo_agent import ontology
from mondo_agent.ontology import (
    DISEASE,
    PAGE_SIZE as PAGE_SIZE,
    SHA256 as SHA256,
    VERSION as VERSION,
    URL as URL,
    prepare as prepare,
    read_snapshot as read_snapshot,
    norm,
)
from .catalog import code_key

SKOS = "http://www.w3.org/2004/02/skos/core#"
PREDICATES = {"exactMatch", "narrowMatch", "broadMatch", "relatedMatch", "closeMatch"}
PREFIX = {"ICD10CM": "10", "ICD9CM": "9", "ICD9": "9"}


class Mondo(ontology.Mondo):
    def __init__(self, graph):
        super().__init__(graph)
        self.codes = defaultdict(dict)
        for node in graph["nodes"]:
            mid = ontology.curie(node["id"])
            if mid == DISEASE or mid not in self.terms:
                continue
            meta = node.get("meta", {})
            refs = self.terms[mid]["identifiers"]
            for ref in refs:
                ns, value = ref.split(":", 1)
                self._link(mid, ns, value, "xref")
            for prop in meta.get("basicPropertyValues", []):
                pred = prop["pred"]
                if not pred.startswith(SKOS) or pred[len(SKOS) :] not in PREDICATES:
                    continue
                hit = re.fullmatch(
                    r"https?://purl.bioontology.org/ontology/(ICD10CM|ICD9CM|ICD9)/([^/]+)", prop["val"]
                )
                if hit:
                    self._link(mid, *hit.groups(), pred[len(SKOS) :])

    def _link(self, mid, ns, value, predicate):
        if ns not in PREFIX:
            return
        ver = PREFIX[ns]
        code = code_key("diagnoses", ver, value)
        if code:
            self.codes[ver, code].setdefault(mid, set()).add(f"{predicate}:{ns}:{value}")

    def candidates(self, item):
        if not item.is_diagnosis or not item.title:
            return []
        matches = {m: set(e) for m, e in self.codes.get((item.version, item.code), {}).items()}
        for mid, kind in self.labels.get(norm(item.title), {}).items():
            matches.setdefault(mid, set()).add(kind)
        # A less specific label may help review, never justify an automatic equivalence.
        if not matches:
            main = re.split(
                r", | with(?:out)? | due to | in diseases classified ", norm(item.title), maxsplit=1
            )[0]
            if len(main) >= 5 and main != norm(item.title):
                for mid in self.labels.get(main, {}):
                    matches[mid] = {"partial_label"}
        return [
            dict(id=m, name=self.terms[m]["name"], evidence=sorted(matches[m])) for m in sorted(matches)
        ]


def classify(item, candidates):
    """Only an explicit, unambiguous ICD-CM exactMatch may yield a MONDO suggestion."""
    if not item.title:
        return "icd_unknown", ""
    if not item.is_diagnosis:
        return "icd_only", ""
    if not candidates:
        return "unmatched", ""
    if len(candidates) == 1:
        only = candidates[0]
        ns = "ICD10CM" if item.version == "10" else "ICD9CM"
        links = {s.split(":", 1)[0] for s in only["evidence"] if ":" in s and s.split(":")[1] == ns}
        if links & PREDICATES == {"exactMatch"}:
            return "suggested", only["id"]
    return "review", ""
