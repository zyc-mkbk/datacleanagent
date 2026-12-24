"""Local HPO lookup by identifier or by an explicitly given phenotype."""

from .jax import check_label, normalize
from .ontology import Ontology, RELEASE


class HPO:
    version = RELEASE
    source = "https://purl.obolibrary.org/obo/" + RELEASE + "/hp.obo"

    def __init__(self):
        self.db = Ontology()

    async def find(self, term):
        code = term.upper()
        if code.startswith("HP:"):
            ids = [code] if code in self.db.terms else []
        else:
            ids = sorted(self.db.names.get(normalize(check_label(term)), ()))
        return [
            {
                "id": key,
                "name": self.db.terms[key]["name"],
                "match": "identifier" if key == code else "label_or_synonym",
            }
            for key in ids
        ]

    async def related(self, entry):
        return {kind: self.db.fetch(kind, entry["id"], "") for kind in ("parents", "children")}
