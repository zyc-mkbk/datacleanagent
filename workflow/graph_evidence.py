"""Host-only Val training ledger. New runs use versioned Agent evidence.
Legacy proofs remain available to historical standalone audits.
"""
from __future__ import annotations

import csv
import hashlib
import json
import re
import shutil
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from tempfile import TemporaryDirectory

from workflow.graph_pseudo import (_check_review, _csv_files, _load_reviews, _paired_rows,
                                   _paired_cells, _prediction_rows, _with_graph_flags)
from workflow.graph_replay import tree_sha256

_EVENTS = {"icu/chartevents", "icu/inputevents", "icu/outputevents",
           "icu/datetimeevents", "icu/procedureevents"}
_DATES = {
    "hosp/admissions": {"admittime", "dischtime", "deathtime", "edregtime", "edouttime"},
    "hosp/patients": {"dod"},
    "icu/icustays": {"intime", "outtime"},
    "icu/chartevents": {"charttime"},
    "icu/datetimeevents": {"charttime"},
    "icu/inputevents": {"starttime", "endtime"},
    "icu/outputevents": {"charttime"},
    "icu/procedureevents": {"starttime", "endtime"},
}
_NUMERIC_ID = re.compile(r"[1-9][0-9]*")
_ISO = re.compile(r"([0-9]{4}-[0-9]{2}-[0-9]{2})(?:[ T][0-9]{2}:[0-9]{2}:[0-9]{2}(?:\.[0-9]+)?)?")
Cell = tuple[str, int, str]
Slot = tuple[str, int, str, str]


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _impossible_date(text: str) -> bool:
    # Empty fields, partial dates, unknown formats and possible sentinel zeros
    # do not establish an error. Even a valid date does not prove correctness.
    match = _ISO.fullmatch(text)
    if not match or any(int(part) == 0 for part in match[1].split("-")):
        return False
    try:
        date.fromisoformat(match[1])
    except ValueError:
        return True
    return False


def _anchors(path: Path, key: str, fields: tuple[str, ...]):
    """An invalid, repeated or incomplete key never selects a parent."""
    result = {}
    if not path.is_file():
        return result
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for index, row in enumerate(csv.DictReader(stream, strict=True), 1):
            ident = row.get(key)
            if not ident or not _NUMERIC_ID.fullmatch(ident):
                continue
            values = tuple(row.get(name) for name in fields)
            if ident in result or not all(x and _NUMERIC_ID.fullmatch(x) for x in values):
                result[ident] = None
            else:
                result[ident] = (index, *values)
    return result


@dataclass(frozen=True)
class _Label:
    id: str
    rule: str
    label: int
    replacement: str | None
    witness_id: str | None
    version: int
    sources: tuple[Cell, ...] = ()


def _rebuild(raw: Path, out: Path, corrections: dict[Cell, str]):
    """Build a single consistent graph view from verified repairs only."""
    tables = {k[0] for k in corrections}
    for table, src in _csv_files(raw).items():
        dest = out / src.relative_to(raw)
        dest.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
        if table not in tables:
            shutil.copyfile(src, dest)
            continue
        with (src.open(encoding="utf-8-sig", newline="") as inf,
              dest.open("x", encoding="utf-8", newline="") as outf):
            rows, writer = csv.reader(inf, strict=True), csv.writer(outf)
            header = next(rows)
            writer.writerow(header)
            columns = [(i, name.strip()) for i, name in enumerate(header)]
            for index, row in enumerate(rows, 1):
                for column, name in columns:
                    key = (table, index, name)
                    if key in corrections:
                        row[column] = corrections.pop(key)
                writer.writerow(row)
    if corrections:
        raise ValueError("verified repair missing from raw view")


class EvidenceLedger:
    """One private ledger per Val run. Only committed rounds affect later fits."""

    def __init__(self, raw: Path, root: Path):
        self.raw = Path(raw).resolve(strict=True)
        self.root = Path(root).resolve()
        if self.root.is_relative_to(self.raw) or not self.raw.is_dir():
            raise ValueError("a private ledger outside the Val input is required")
        self.raw_digest = tree_sha256(self.raw)
        self.admissions = _anchors(self.raw / "hosp/admissions.csv", "hadm_id", ("subject_id",))
        self.stays = _anchors(self.raw / "icu/icustays.csv", "stay_id", ("hadm_id", "subject_id"))
        self.root.mkdir(mode=0o700, parents=True, exist_ok=False)
        self.active: dict[Slot, _Label] = {}
        self.suspended: dict[Slot, int] = {}
        self.seen_support: dict[tuple, int] = {}
        self.round = 0

    def _subject(self, table, index, row, reviews, *, allow_uncertain=False):
        """Both original parent rows and the shared admission link must agree."""
        stay, hadm = row.get("stay_id"), row.get("hadm_id")
        admission, icu = self.admissions.get(hadm), self.stays.get(stay)
        if not admission or not icu or (hadm, admission[1]) != icu[1:]:
            return None
        for source, number, keys in (
            (table, index, ("stay_id", "hadm_id")),
            ("hosp/admissions", admission[0], ("hadm_id", "subject_id")),
            ("icu/icustays", icu[0], ("stay_id", "hadm_id", "subject_id")),
        ):
            for name in keys:
                reviewed = reviews.get((source, number, name))
                if reviewed and (reviewed[0] == "error" or (reviewed[0] == "uncertain" and not allow_uncertain)):
                    return None
        return admission[1]

    def _verify(self, repaired, reviews):
        """Return proofs for this round only, independently of prior evidence."""
        proofs, links = {}, {}
        supports, ambiguous, invalidated = set(), set(), set()
        pending = dict(reviews)
        for table, index, old, new in _paired_rows(self.raw, repaired):
            subject = None
            if table in _EVENTS and "subject_id" in old:
                subject = self._subject(table, index, old, reviews)
                link = (table, old.get("stay_id"), old.get("hadm_id"))
                key = (table, index, "subject_id")
                if subject is None or old["subject_id"] != subject:
                    ambiguous.add(link)
                if (subject is None and (*key, "raw") in self.active and
                        self._subject(table, index, old, reviews, allow_uncertain=True) is None):
                    # An explicit error on an anchor withdraws its support.
                    # Uncertainty alone must not change a prior decision.
                    invalidated.add(key)
            for column, original in old.items():
                cell = table, index, column
                review = pending.pop(cell, None)
                if review is None:
                    if original != new[column]:
                        raise ValueError("unreviewed edit in evidence source")
                    continue
                _check_review(review, original, new[column])
                decision, _, actual, changed = review
                if decision == "uncertain":
                    continue
                if column in _DATES.get(table, ()) and decision == "error" and _impossible_date(original):
                    proofs[(*cell, "raw")] = (1, "impossible_calendar_date_v1", None)
                if column != "subject_id" or subject is None:
                    continue
                links[cell] = link
                wrong = original != subject
                if (decision == "error") != wrong:
                    continue
                proofs[(*cell, "raw")] = (int(wrong), "unique_icu_admission_subject_v1", None)
                if not wrong:
                    supports.add(link)
                elif changed and actual == subject:
                    proofs[(*cell, "repaired")] = (0, "unique_icu_admission_subject_v1", subject)
        if pending:
            raise ValueError("review references a missing raw cell")
        return proofs, links, supports - ambiguous, invalidated

    def _agent_step(self, decisions, repaired, predictions, turn):
        """Resolve dependencies using original coordinates. Never consult target tables."""
        active, paused, seen = self.active.copy(), self.suspended.copy(), self.seen_support.copy()
        revoked = {}
        audit = Counter(reviews=len(decisions), added=0, restored=0, conflicts=0,
                        unsupported=0, unverified_repairs=0, duplicates=0,
                        uncertain=sum(r[0] == "uncertain" for r in decisions.values()))
        pending = set(decisions)
        needed = set(decisions.required)
        alarmed = set()
        cells = _paired_cells(self.raw, repaired)
        for cell, old, new, flag in _with_graph_flags(cells, _prediction_rows(predictions)):
            if cell in pending:
                _check_review(decisions[cell], old, new)
                pending.remove(cell)
            elif old != new:
                raise ValueError("unreviewed change in evidence source")
            if cell in needed:
                needed.remove(cell)
                if flag:
                    alarmed.add(cell)
        if pending or needed:
            raise ValueError("missing review or source coordinate")
        if decisions.version == 1:
            # Old seven-column scripts are replayable but have no Agent evidence.
            audit["legacy_without_basis"] = len(decisions)
            return active, paused, seen, audit, revoked

        def pause(slot, reason):
            previous = active.pop(slot, None)
            if previous:
                revoked[previous.id] = reason
                paused[slot] = turn
                audit["conflicts"] += 1
                if slot[3] == "raw":
                    pause((*slot[:3], "repaired"), "raw_claim_withdrawn")

        # Record disputes before considering candidates. A same-turn counterclaim
        # cannot replace a withdrawn claim or serve as another claim's witness.
        for cell, (decision, _, new, changed) in decisions.items():
            if decision == "uncertain":
                continue
            raw, fix = (*cell, "raw"), (*cell, "repaired")
            if raw in active and active[raw].label != int(decision == "error"):
                pause(raw, "opposite_review")
            elif changed and fix in active and active[fix].replacement != new:
                pause(fix, "different_repair")

        def supports(cell, refs):
            # Follow the full chain of clean witnesses. A second alarm needs
            # positive evidence of its own, independent of the target cell.
            sources = set()
            visiting = {cell}
            stack = [(r, False) for r in refs]
            while stack:
                node, done = stack.pop()
                if done:
                    visiting.remove(node)
                    sources.add(node)
                    continue
                if node in visiting:
                    audit["circular"] += 1
                    return None
                if node in sources:
                    continue
                slot = (*node, "raw")
                review = decisions.get(node)
                if slot in paused or (slot in active and active[slot].label):
                    audit["disputed_source"] += 1
                    return None
                if review:
                    if review[0] != "clean":
                        audit["disputed_source"] += 1
                        return None
                    nested = decisions.traces[node].sources
                elif node in alarmed:
                    audit["alarm_without_confirmation"] += 1
                    return None
                elif slot in active:
                    # Preserve the provenance of an earlier clean decision, so
                    # a later review cannot use it to prove its own premise.
                    nested = active[slot].sources
                else:
                    nested = ()
                visiting.add(node)
                stack.append((node, True))
                stack.extend((r, False) for r in nested)
            return tuple(sorted(sources))

        # Only a supported adverse finding invalidates dependent evidence.
        # An undecided or unreviewed source by itself is not a retraction.
        proofs = {}
        invalid = {s[:3] for s in paused if s[3] == "raw"}
        for cell, trace in decisions.traces.items():
            decision, _, new, changed = decisions[cell]
            if decision == "uncertain":
                continue
            src = supports(cell, trace.sources)
            if src is None:
                audit["unsupported"] += 1
                continue
            proofs[(*cell, "raw")] = (int(decision == "error"), trace.rule, None, src)
            if decision == "error":
                invalid.add(cell)
            if changed:
                fix_src = supports(cell, trace.repair_sources) if trace.repair_sources else None
                if fix_src:
                    proofs[(*cell, "repaired")] = (0, trace.rule, new, fix_src)
                else:
                    audit["unverified_repairs"] += 1

        # Historical claims can depend on sources reviewed in a later turn.
        # Withdraw transitively, including repairs of a withdrawn raw judgment.
        users = defaultdict(list)
        for slot, item in active.items():
            for source in item.sources:
                users[source].append(slot)
        queue = list(invalid)
        while queue:
            for slot in users.pop(queue.pop(), ()):
                pause(slot, "source_withdrawn")
                if slot[3] == "raw" and slot[:3] not in invalid:
                    invalid.add(slot[:3])
                    queue.append(slot[:3])

        for slot, (label, rule, replacement, sources) in proofs.items():
            fresh = any((slot, ref) not in seen for ref in sources)
            for ref in sources:
                seen.setdefault((slot, ref), turn)
            if slot in active:
                audit["duplicates"] += 1
                continue
            if any((*ref, "raw") in paused for ref in sources):
                audit["disputed_source"] += 1
                continue
            if slot[3] == "repaired" and (*slot[:3], "raw") not in active:
                continue
            if slot in paused:
                if paused[slot] == turn or not fresh:
                    audit["awaiting_new_support"] += 1
                    continue
                del paused[slot]
                audit["restored"] += 1
            uid = _digest((self.raw_digest, slot, label, rule, replacement, turn, sources))
            active[slot] = _Label(uid, rule, label, replacement, None, turn, sources)
            audit["added"] += 1
        return active, paused, seen, audit, revoked

    def _legacy_step(self, decisions, repaired, round_index):
        proofs, links, supports, invalidated = self._verify(repaired, decisions)
        active, paused, seen = self.active.copy(), self.suspended.copy(), self.seen_support.copy()
        audit = Counter(reviews=len(decisions), uncertain=sum(r[0] == "uncertain" for r in decisions.values()),
                        unsupported=0, unverified_repairs=0, restored=0, conflicts=0, added=0)
        revoked = {}
        for link in supports:
            seen.setdefault(link, round_index)

        def pause(slot, reason):
            if slot in active:
                revoked[active.pop(slot).id] = reason
                paused[slot] = round_index
                audit["conflicts"] += 1
                if slot[3] == "raw":
                    pause((*slot[:3], "repaired"), "raw_claim_withdrawn")

        for cell in invalidated:
            pause((*cell, "raw"), "anchor_disputed")
        for cell, (decision, _, replacement, confirmed) in decisions.items():
            if decision == "uncertain":
                continue
            raw_slot, fix_slot = (*cell, "raw"), (*cell, "repaired")
            if raw_slot not in proofs:
                audit["unsupported"] += 1
            if confirmed and fix_slot not in proofs:
                audit["unverified_repairs"] += 1
            prior = active.get(raw_slot)
            if prior and prior.label != int(decision == "error"):
                pause(raw_slot, "opposite_review")
            elif confirmed and fix_slot in active and active[fix_slot].replacement != replacement:
                pause(fix_slot, "different_repair")

        # A restored claim cannot outlive its independent supporting decision.
        # A restored claim cannot itself serve as a witness, so one pass suffices.
        withdrawn = set(revoked)
        for slot, claim in list(active.items()):
            if claim.witness_id in withdrawn:
                pause(slot, "witness_withdrawn")

        def admit(slot, witness_id=None):
            label, rule, replacement = proofs[slot]
            if witness_id:
                del paused[slot]
                rule += "+new_independent_event_agrees_with_both_parents"
                audit["restored"] += 1
            uid = _digest((self.raw_digest, slot, label, rule, replacement, witness_id, round_index))
            active[slot] = _Label(uid, rule, label, replacement, witness_id, round_index)
            audit["added"] += 1

        # First admit ordinary raw claims, then restore suspended claims only
        # when another *new* table independently supports both original parents.
        witnesses = {}
        for slot in proofs:
            if slot[3] != "raw" or slot in paused:
                continue
            if slot not in active:
                admit(slot)
            claim = active[slot]
            link = links.get(slot[:3])
            if link in supports and not claim.label and not claim.witness_id:
                witnesses.setdefault(link, claim.id)

        for slot in sorted(proofs, key=lambda s: s[3] != "raw"):
            cell = slot[:3]
            if slot in active or (slot[3] == "repaired" and (*cell, "raw") not in active):
                continue
            if slot not in paused:
                admit(slot)
                continue
            link = links.get(cell)
            if link:
                for other in sorted(_EVENTS - {cell[0]}):
                    candidate = (other, *link[1:])
                    if candidate in witnesses and seen[candidate] > paused[slot]:
                        admit(slot, witnesses[candidate])
                        break
        return active, paused, seen, audit, revoked

    def update(self, round_index: int, reviews: Path, repaired: Path, output: Path, *,
               predictions: Path | None = None) -> dict:
        if type(round_index) is not int or round_index <= self.round:
            raise ValueError("evidence updates must follow Val round order")
        repaired, output = Path(repaired).resolve(strict=True), Path(output).resolve()
        if output.exists() or any(output.is_relative_to(p) for p in (self.raw, repaired)):
            raise ValueError("evidence output must be fresh and outside the input views")
        if tree_sha256(self.raw) != self.raw_digest:
            raise ValueError("original Val view changed")
        if Path(reviews).is_symlink() or not Path(reviews).is_file():
            raise ValueError("invalid review file")
        with Path(reviews).open("rb") as stream:
            review_hash = hashlib.file_digest(stream, "sha256").hexdigest()
        decisions = _load_reviews(Path(reviews))
        if predictions is not None:
            state = self._agent_step(decisions, repaired, Path(predictions), round_index)
        elif decisions.version == 1:
            state = self._legacy_step(decisions, repaired, round_index)
        else:
            raise ValueError("versioned evidence requires the original graph predictions")
        active, paused, seen, audit, revoked = state
        audit["active_cells"] = len({slot[:3] for slot in active})
        counts = {"raw_error": 0, "raw_clean": 0, "repaired_clean": 0}
        corrections = {}
        for slot, item in active.items():
            if slot[3] == "repaired":
                corrections[slot[:3]] = item.replacement
                counts["repaired_clean"] += 1
            else:
                counts["raw_error" if item.label else "raw_clean"] += 1
        audit.update(active=len(active), suspended=len(paused), withdrawn=len(revoked))
        output.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with TemporaryDirectory(dir=output.parent) as temp:
            stage = Path(temp) / "evidence"
            stage.mkdir(mode=0o700)
            repaired_hash = None
            if corrections:
                _rebuild(self.raw, stage / "repaired", corrections)
                repaired_hash = tree_sha256(stage / "repaired")
            labels = sorted(active)
            ids = [active[slot].id for slot in labels]
            digest = _digest([self.raw_digest, repaired_hash, ids])
            with (stage / "pseudo_cells.csv").open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["table", "raw_row_index", "column", "view", "label"])
                for slot in labels:
                    writer.writerow([*slot, active[slot].label])
            if tree_sha256(self.raw) != self.raw_digest:
                raise ValueError("original Val view changed during evidence verification")
            with (stage / "pseudo_cells.csv").open("rb") as stream:
                pseudo_hash = hashlib.file_digest(stream, "sha256").hexdigest()
            with Path(reviews).open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != review_hash:
                    raise ValueError("review changed during evidence collection")
            private = dict(round=round_index, review_version=decisions.version,
                           review_sha256=review_hash,
                           raw_sha256=self.raw_digest, pseudo_sha256=pseudo_hash,
                           repaired_sha256=repaired_hash, digest=digest, audit=dict(audit),
                           counts=counts, revoked_ids=sorted(revoked), withdrawal_reasons=revoked,
                           labels=[{"id": active[s].id, "rule": active[s].rule, "view": s[3],
                                    "first_round": active[s].version, "witness_id": active[s].witness_id,
                                    "source_count": len(active[s].sources), "coordinate_sha256": _digest(s[:3])} for s in labels])
            record = self.root / f"round_{round_index:04d}.json"
            with record.open("x", encoding="utf-8") as stream:
                try:
                    json.dump(private, stream, indent=2)
                    stream.flush()
                    stage.rename(output)
                except BaseException:
                    record.unlink(missing_ok=True)
                    raise
        self.active, self.suspended, self.seen_support, self.round = active, paused, seen, round_index
        return {"pseudo_cells": str(output / "pseudo_cells.csv"),
                "repaired_root": str(output / "repaired" if repaired_hash else repaired),
                "views": {"raw": self.raw_digest, "pseudo": pseudo_hash, "repaired": repaired_hash},
                "label_ids": ids, "revoked_ids": sorted(revoked), "digest": digest,
                "counts": counts, "audit": dict(audit)}
