"""Query MONDO on its own by concept, primary label or exact synonym."""

from .ontology import Mondo, RELATIONS, URL, VERSION, norm, read_snapshot


class MONDO:
    source, version = URL, VERSION

    def __init__(self):
        self.db = Mondo(read_snapshot())

    async def find(self, term):
        code = term.upper()
        if code.startswith("MONDO:"):
            matches = {code: "identifier"} if code in self.db.terms else {}
        else:
            matches = self.db.labels.get(norm(term), {})
        return [
            dict(id=mid, name=self.db.terms[mid]["name"], match=matches[mid]) for mid in sorted(matches)
        ]

    async def related(self, entry):
        return {kind: self.db.page(entry["id"], kind) for kind in RELATIONS}
