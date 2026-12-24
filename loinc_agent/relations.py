"""Bounded, versioned LOINC relation queries. No patient rows or model-written facts."""

import json
import re
import sqlite3
from datetime import datetime, timezone
from urllib.parse import urlencode

import httpx

if __package__:
    from .tools import CODE, LOOKUP, LookupErrorLOINC, definition
else:
    from tools import CODE, LOOKUP, LookupErrorLOINC, definition


SYSTEM = "http://loinc.org"
QUESTIONNAIRE = "https://fhir.loinc.org/Questionnaire/"
PART = re.compile(r"LP[0-9]{1,9}-[0-9]")
TARGET = re.compile(r"(?:LP|LG|LL|LA)?[0-9]{1,9}-[0-9]")
FIELDS = dict(component="COMPONENT", system="SYSTEM", property="PROPERTY", time="TIME_ASPCT",
              scale="SCALE_TYP", method="METHOD_TYP", category="category",
              parent="parent", child="child", member_of_panel="Questionnaire.item.code")
PAGE_SIZE = 10
MAX_CALLS = 6


def open_cache(path):
    path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    db = sqlite3.connect(path)
    db.execute("CREATE TABLE IF NOT EXISTS pages(ref TEXT PRIMARY KEY, evidence TEXT NOT NULL)")
    return db


def cached_page(db, ref):
    row = db.execute("SELECT evidence FROM pages WHERE ref=?", (ref,)).fetchone()
    if not row:
        return None
    page = json.loads(row[0])
    # Older caches included the response digest in the public source metadata.
    page.get("source", {}).pop("sha256", None)
    return page


def _properties(data, code, version):
    info = definition(data, code)
    # Hierarchy-only LP nodes may omit STATUS. Terms still require an explicit ACTIVE.
    status = info.get("STATUS")
    if (info.get("version") != version
            or not (status == "ACTIVE" or (PART.fullmatch(code) and status is None))
            or info.get("inactive", "").lower() == "true"
            or not any(p.get("name") == "code" and p.get("valueCode") == code
                       for p in data["parameter"])):
        raise LookupErrorLOINC("invalid_or_inactive_code")
    found = {}
    for p in data["parameter"]:
        if p["name"] != "property":
            continue
        pair = {x["name"]: x for x in p["part"]}
        predicate = pair["code"]["valueCode"]
        obj = pair["value"].get("valueCoding", {})
        target = obj.get("code", "")
        if (predicate in FIELDS.values() and obj.get("system") == SYSTEM
                and TARGET.fullmatch(target) and target != code):
            found.setdefault(predicate, {})[target] = {"code": target, "name": obj.get("display", "")}
    return found, status or "not_provided"


def _panel(data, code, panel, version):
    """Verify actual membership. A hierarchy parent or co-test is never a panel assertion."""
    if data.get("resourceType") == "Bundle":
        resources = [entry["resource"] for entry in data.get("entry", [])]
        if len(resources) != 1:
            raise LookupErrorLOINC("panel_not_unique_or_unavailable")
        data = resources[0]
    if (data.get("resourceType") != "Questionnaire" or data.get("version") != version
            or data.get("url") != f"{SYSTEM}/q/{panel}" or data.get("status") not in ("draft", "active")
            or not any(x.get("system") == SYSTEM and x.get("code") == panel for x in data.get("code", []))):
        raise LookupErrorLOINC("panel_mismatch")

    def walk(items, path):
        for row in items:
            ids = [x["code"] for x in row.get("code", []) if x.get("system") == SYSTEM
                   and CODE.fullmatch(x.get("code", ""))]
            if code in ids:
                yield [*path, code]
            yield from walk(row.get("item", []), [*path, ids[0] if len(ids) == 1 else None])

    path = min(walk(data["item"], [panel]), key=len, default=None)
    if path is None:
        return {}
    return {FIELDS["member_of_panel"]: {panel: dict(code=panel, name=data.get("title", ""),
            path=path, questionnaire_status=data["status"])}}


class Relations:
    """A session is scoped to one verified term. Only directly returned Parts can be expanded."""

    def __init__(self, client, db, code, version):
        if not CODE.fullmatch(code) or not re.fullmatch(r"\d+\.\d+", version):
            raise ValueError("invalid LOINC code or version")
        self.client, self.db = client, db
        self.code, self.version = code, version
        self.parts, self.resources, self.calls = set(), {}, []
        self.http_calls = 0

    async def _load(self, subject, panel):
        key = (subject, panel)
        if key not in self.resources:
            if panel:
                url, params = QUESTIONNAIRE, {"url": f"{SYSTEM}/q/{panel}", "version": self.version}
            else:
                url, params = LOOKUP, {"system": SYSTEM, "code": subject, "version": self.version}
            self.http_calls += 1
            try:
                response = await self.client.get(url, params=params, follow_redirects=False,
                                                 headers={"Accept": "application/fhir+json"})
                if response.status_code != 200:
                    raise LookupErrorLOINC(f"loinc_http_{response.status_code}")
                if len(response.content) > 2_000_000:
                    raise LookupErrorLOINC("response_too_large")
                data = response.json()
                if panel:
                    values, status = _panel(data, subject, panel, self.version), None
                else:
                    values, status = _properties(data, subject, self.version)
            except httpx.HTTPError:
                raise LookupErrorLOINC("loinc_transport") from None
            except (TypeError, ValueError, KeyError, AttributeError, RecursionError):
                raise LookupErrorLOINC("malformed_response") from None
            source = dict(url=url + "?" + urlencode(params), version=self.version,
                          retrieved_at=datetime.now(timezone.utc).isoformat(timespec="seconds"))
            if status:
                source["subject_status"] = status
            self.resources[key] = values, source
        return self.resources[key]

    async def query(self, relations, *, part_code="", panel_code="", page=0):
        if len(self.calls) >= MAX_CALLS:
            raise LookupErrorLOINC("query_limit")
        event = {"refs": [], "cache_hits": 0}
        self.calls.append(event)
        if (not isinstance(relations, list) or not 1 <= len(relations) <= len(FIELDS)
                or any(not isinstance(k, str) or k not in FIELDS for k in relations)):
            event["error"] = "invalid_relations"
        elif type(page) is not int or not 0 <= page <= 9:
            event["error"] = "invalid_page"
        elif not isinstance(part_code, str) or (part_code and (
                part_code not in self.parts or set(relations) - {"parent", "child"})):
            event["error"] = "invalid_part_code"
        elif (not isinstance(panel_code, str) or ("member_of_panel" in relations) != bool(panel_code)
              or (panel_code and (not CODE.fullmatch(panel_code) or panel_code == self.code))):
            event["error"] = "invalid_panel_code"
        if "error" in event:
            raise LookupErrorLOINC(event["error"])
        subject = part_code or self.code
        event["subject"] = subject
        event["relations"] = list(dict.fromkeys(relations))
        if panel_code:
            event["checked_panel"] = panel_code
        result = []
        unavailable = {}
        for kind in event["relations"]:
            panel = panel_code if kind == "member_of_panel" else ""
            ref = f"{self.version}/{subject}/{kind}/{panel or '-'}/{page}"
            row = cached_page(self.db, ref)
            if row is None:
                try:
                    if panel in unavailable:
                        raise LookupErrorLOINC(unavailable[panel])
                    values, source = await self._load(subject, panel)
                except LookupErrorLOINC as exc:
                    unavailable[panel] = str(exc)
                    event.setdefault("errors", {})[kind] = str(exc)
                    result.append({"relation": kind, "error": str(exc)})
                    continue
                matches = values.get(FIELDS[kind], {})
                start = page * PAGE_SIZE
                targets = [matches[k] for k in sorted(matches)[start:start + PAGE_SIZE]]
                row = dict(subject=subject, relation=kind, field=FIELDS[kind], targets=targets,
                           page=page, total=len(matches), more=start + PAGE_SIZE < len(matches),
                           source=source)
                if panel:
                    row["checked_panel"] = panel
                with self.db:
                    self.db.execute("INSERT OR IGNORE INTO pages VALUES (?,?)",
                                    (ref, json.dumps(row, ensure_ascii=False, separators=(",", ":"))))
                row = cached_page(self.db, ref)
            else:
                event["cache_hits"] += 1
            event["refs"].append(ref)
            if not part_code:
                self.parts.update(t["code"] for t in row["targets"] if PART.fullmatch(t["code"]))
            result.append(row)
        return result
