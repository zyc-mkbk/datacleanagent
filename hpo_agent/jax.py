"""A single public phenotype term, read-only JAX requests, and a verifiable audit trail."""

import hashlib
import re
from datetime import datetime, timezone

import httpx

from lib.terminology.scripts import ScriptRunner


API = "https://ontology.jax.org/api/hp"
CODE = re.compile(r"HP:[0-9]{7}")
SEARCH = API + "/search"
PHENOTYPE = "HP:0000118"
RELATIONS = ("parents", "children")


def normalize(name):
    return " ".join(name.split()).casefold()


def check_label(term):
    """Only short, public English terms are supported. This is not de-identification."""
    if not isinstance(term, str) or not re.fullmatch(r"[A-Za-z][A-Za-z' -]{2,89}", term):
        raise ValueError("请输入一个公开英文表型名称，不能输入病历、数值或编号。")
    if len(term.split()) > 10 or re.search(r"\b(no|not|without|denies|possible|suspected|unlikely|history|absent|negative|patient|family)\b", term, re.I):
        raise ValueError("仅接收独立术语。否定、不确定和家族史请通过 CSV 的 assertion 标记。")
    return " ".join(term.split())


def compact(row, *, detail=True):
    if not isinstance(row, dict) or not CODE.fullmatch(str(row.get("id", ""))):
        raise ValueError("invalid term identifier")
    name = row.get("name")
    if not isinstance(name, str) or not name.strip() or row.get("obsolete") or row.get("isObsolete"):
        raise ValueError("missing or obsolete term")
    term = dict(id=row["id"], name=name)
    if detail:
        synonyms = row.get("synonyms") or []
        if not isinstance(synonyms, list) or not all(isinstance(x, str) for x in synonyms):
            raise ValueError("invalid synonyms")
        term.update(definition=row.get("definition") or "", synonyms=synonyms)
        if not isinstance(term["definition"], str):
            raise ValueError("invalid definition")
        term["zh"] = next((t["name"] for t in row.get("translations") or []
                           if t.get("language") == "ZH" and t.get("status") == "OFFICIAL"
                           and isinstance(t.get("name"), str)), "")
    return term


def matches(label, term):
    return normalize(label) in {normalize(t) for t in [term["name"], *term["synonyms"]]}


class HPOWorkspace(ScriptRunner):
    """Agent scripts never have network access. Rebuild requests from a fixed term and observed IDs."""

    def __init__(self, client, term, *, snapshot=None):
        if (client is None) == (snapshot is None):
            raise ValueError("选择一种术语来源")
        self.snapshot_db = snapshot
        self.term = check_label(term)
        super().__init__(client, {"term": self.term})
        self.hits = {}
        self.checked = {}
        self.edges = {}
        self.searched = False

    def _route(self, url, params):
        if not isinstance(url, str) or not isinstance(params, dict):
            raise ValueError
        if url == SEARCH:
            query = {"q": self.term, "page": 0, "limit": 10}
            if "q" not in params or any(query.get(k) != v or k not in query for k, v in params.items()):
                raise ValueError
            return "search", "", SEARCH, query
        match = re.fullmatch(re.escape(API) + r"/terms/HP(?::|%3[Aa])([0-9]{7})(?:/(parents|children|ancestors))?", url)
        if not match or params:
            raise ValueError
        code = "HP:" + match[1]
        action = match[2] or "detail"
        if code not in self.hits or (action != "detail" and code not in self.checked):
            raise ValueError
        return action, code, API + "/terms/" + code + ("/" + action if match[2] else ""), {}

    def _parse(self, action, code, raw):
        if action == "search":
            terms, total = raw["terms"], raw["totalCount"]
            if not isinstance(terms, list) or not isinstance(total, int) or len(terms) > total or len(terms) > 10:
                raise ValueError("unexpected search result")
            hits = [compact(t) for t in terms]
            if len({t["id"] for t in hits}) != len(hits):
                raise ValueError("duplicate result")
            self.hits = {t["id"]: t for t in hits}
            self.searched = True
            return dict(terms=hits, totalCount=total)
        if action == "detail":
            term = compact(raw)
            if term["id"] != code or term["name"] != self.hits[code]["name"]:
                raise ValueError("term mismatch")
            self.checked[code] = term
            return term
        if not isinstance(raw, list):
            raise ValueError("unexpected relationship response")
        rows = [compact(t, detail=False) for t in raw]
        self.edges[(code, action)] = rows
        return rows

    async def request(self, url, params, *, source="agent"):
        if len(self.requests) >= 24:
            return 429, {"error": "request limit"}
        event = dict(source=source, action="blocked")
        self.requests.append(event)
        try:
            action, code, path, query = self._route(url, params)
        except (TypeError, ValueError):
            event["error"] = "invalid_request"
            return 403, {"error": "Use the exact public term, then a returned HP identifier, then its hierarchy."}
        key = (action, code)
        event.update(action=action, id=code, cached=key in self.cache)
        if key in self.cache:
            return 200, self.cache[key]
        try:
            if self.snapshot_db is not None:
                event.update(source_db="HPO_OBO", sha256=self.snapshot_db.sha)
                data = self._parse(action, code, self.snapshot_db.fetch(action, code, self.term))
                self.cache[key] = data
                return 200, data
            response = await self.client.get(path, params=query, follow_redirects=False)
            event.update(url=str(response.request.url), http=response.status_code,
                         retrieved_at=datetime.now(timezone.utc).isoformat(),
                         sha256=hashlib.sha256(response.content).hexdigest())
            if response.status_code != 200 or len(response.content) > 4_000_000:
                raise ValueError
            data = self._parse(action, code, response.json())
            self.cache[key] = data
            return 200, data
        except (httpx.HTTPError, TypeError, KeyError, AttributeError, ValueError, RecursionError) as exc:
            event["error"] = type(exc).__name__
            return 502, {"error": "JAX request or verification failed"}

    async def read(self, action, code=""):
        """Host-side lookup or verification. The model cannot forge these audit records."""
        if (action, code) in self.cache:
            return self.cache[(action, code)]
        url = SEARCH if action == "search" else f"{API}/terms/{code}"
        if action not in ("search", "detail"):
            url += "/" + action
        status, result = await self.request(url, {"q": self.term} if action == "search" else {}, source="host")
        if status != 200:
            raise ValueError("JAX 查询或响应核验失败")
        return result
