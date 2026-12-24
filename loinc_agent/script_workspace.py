"""Run model-written Python in the existing sandbox. Only the parent handles HTTP auth."""

import asyncio
import re
import sys
from pathlib import Path

import httpx

if not __package__ and str(Path(__file__).resolve().parents[1]) not in sys.path:
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from lib.terminology.scripts import ScriptRunner

if __package__:
    from .tools import CODE, SEARCH, LOOKUP, candidates, definition, LookupErrorLOINC
else:
    from tools import CODE, SEARCH, LOOKUP, candidates, definition, LookupErrorLOINC


EXPAND = "https://fhir.loinc.org/ValueSet/$expand"
VALIDATE = "https://fhir.loinc.org/CodeSystem/$validate-code"
ENDPOINTS = {SEARCH: "search", EXPAND: "expand", LOOKUP: "lookup", VALIDATE: "validate"}
SYSTEM = "http://loinc.org"

class ScriptWorkspace(ScriptRunner):
    def __init__(self, client, project, context, *, table=None):
        super().__init__(client, project, context, table=table)
        self.item = project["item"]
        self.searches = {}
        label = project["label"]
        self.terms = {s.casefold(): s for s in (label, (label + " " + project["fluid"]).strip())}
        self.seen, self.checked, self.inactive = set(), {}, set()
        self.version = None

    def _allowed(self, url, p):
        """Rebuild parameters only from approved terms, constants and observed codes."""
        if not isinstance(url, str) or url not in ENDPOINTS or not isinstance(p, dict):
            raise ValueError
        if url in (SEARCH, EXPAND):
            search = url == SEARCH
            field, size = ("query", "rows") if search else ("filter", "count")
            term = self.terms.get(str(p.get(field, "")).strip().casefold())
            if not term or not re.fullmatch(r"[A-Za-z0-9%][A-Za-z0-9 ()/.,+%'-]{0,78}", term):
                raise ValueError
            ok = {field: term, size: int(str(p.get(size, 15)))}
            if not 1 <= ok[size] <= 15:
                raise ValueError
            if search:
                if str(p.get("offset", 0)) != "0":
                    raise ValueError
                ok["offset"] = 0
                if "sortorder" in p:
                    if p["sortorder"] != "COMMON_TEST_RANK asc":
                        raise ValueError
                    ok["sortorder"] = "COMMON_TEST_RANK asc"
            elif p.get("url") == SYSTEM + "/vs":
                ok["url"] = SYSTEM + "/vs"
            else:
                raise ValueError
        else:
            key = "system" if url == LOOKUP else "url"
            code = p.get("code")
            if p.get(key) != SYSTEM or not isinstance(code, str) or code not in self.seen:
                raise ValueError
            ok = {key: SYSTEM, "code": code}
            if url == LOOKUP and self.version:
                ok["version"] = self.version
        if p.keys() - ok.keys() or ("version" in p and p["version"] != self.version):
            raise ValueError
        return ok

    def _audit(self, url, params, data):
        # Inspect actual official responses independently. The script gets the original JSON.
        if url == SEARCH:
            version = data["ResponseSummary"]["LoincVersion"]
            rows = candidates(data)
        elif url == EXPAND:
            version = data["version"]
            rows = [r for r in data["expansion"].get("contains", [])
                    if r.get("system") == SYSTEM and CODE.fullmatch(r.get("code", ""))]
        elif url == LOOKUP:
            info = definition(data, params["code"])
            version = info["version"]
        else:
            flags = {v["name"]: v.get("valueBoolean") for v in data["parameter"]}
            if flags.get("result") is False or flags.get("active") is False:
                self.inactive.add(params["code"])
            return
        if not isinstance(version, str) or not re.fullmatch(r"\d+\.\d+", version) or (
                self.version and version != self.version):
            raise ValueError
        self.version = version
        if url == LOOKUP:
            self.checked[params["code"]] = info
        else:
            # Retain only the candidates actually returned for the legacy audit report.
            query = params["query"] if url == SEARCH else "$expand " + params["filter"]
            hits = self.searches.setdefault(query, {})
            for r in rows:
                hits[r["code"]] = dict(code=r["code"], name=r.get("name") or r.get("display", ""),
                                       status=r.get("status", "INACTIVE" if r.get("inactive") else ""))
            self.seen.update(r["code"] for r in rows)
            self.inactive.update(r["code"] for r in rows if r.get("inactive") or
                                 r.get("status") not in (None, "", "ACTIVE"))

    async def request(self, url, params):
        if len(self.requests) >= 24:
            return 429, {"error": "item request limit"}
        event = {"action": "blocked"}
        self.requests.append(event)
        try:
            safe = self._allowed(url, params)
        except (TypeError, ValueError):
            return 403, {"error": "Use the documented endpoint, exact label or label + fluid, or a returned code."}
        key = (url, tuple(sorted(safe.items())))
        event.update(action=ENDPOINTS[url], params=safe, cached=key in self.cache)
        if key in self.cache:
            return 200, self.cache[key]
        try:
            accept = "application/json" if url == SEARCH else "application/fhir+json"
            r = await self.client.get(url, params=safe, headers={"Accept": accept}, follow_redirects=False)
            event["http"] = r.status_code
            if r.status_code != 200 or len(r.content) > 1024 * 1024:
                raise ValueError
            data = r.json()
            self._audit(url, safe, data)
            self.cache[key] = data
            return 200, data
        except (httpx.HTTPError, ValueError, KeyError, AttributeError, TypeError, LookupErrorLOINC) as exc:
            event["failure"] = type(exc).__name__
            return 502, {"error": "official request or response check failed"}

    def verified(self, code):
        info = self.checked.get(code, {})
        return (code in self.seen and code not in self.inactive and info.get("STATUS") == "ACTIVE"
                and info.get("inactive", "").lower() != "true")

    async def local_query(self, params):
        # Only fixed views of the current item. No script-controlled file paths or filters.
        view = params.get("view") if isinstance(params, dict) else None
        names = getattr(self.table, "view_names", ("labs.csv", "d_labitems.csv", "co_tests.csv"))
        if (self.table is None or view not in names or set(params) != {"view"}
                or len(self.table_reads) >= max(12, 2 * len(names))):
            return 403, {"error": "Unknown view or local read limit"}
        if view not in self.views:
            self.views[view] = await asyncio.to_thread(self.table.read, self.item, view)
        self.table_reads.append(view)
        return 200, self.views[view]
