"""Keep inference, training provenance and freezing decisions independent."""
from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from itertools import zip_longest
from pathlib import Path

from workflow.graph_pseudo import _prediction_rows


@dataclass(frozen=True)
class Detector:
    path: Path
    sha256: str
    labels: frozenset[str] = frozenset()
    digest: str = ""


@dataclass(frozen=True)
class Combination:
    index: int
    detector: Detector
    code: Path
    code_hash: str
    score: float
    predictions: Path


def alarm_changes(before: Path, after: Path, *,
                  on_change: Callable[[tuple[str, int, str], str], None] | None = None) -> dict[str, int]:
    """Compare flags, never floating point score noise or just alarm counts."""
    counts = {"added": 0, "removed": 0}
    for a, b in zip_longest(_prediction_rows(before), _prediction_rows(after)):
        if a is None or b is None or a[0] != b[0] or a[2] != b[2]:
            raise ValueError("candidate predictions differ in coordinates or threshold")
        if a[3] != b[3]:
            change = "added" if b[3] else "removed"
            counts[change] += 1
            if on_change is not None:
                on_change(a[0], change)
    return counts


def choose_next(old: Combination, new: Combination, changes: dict[str, int]) -> Combination:
    if old.code_hash != new.code_hash or old.index != new.index:
        raise ValueError("cannot compare different submissions")
    if new.score > old.score or (new.score == old.score and any(changes.values())):
        return new
    return old


class Selection:
    """Keep all scored pairs. Invalidate by evidence *version*, not model bytes.

    Recomputing over at most 20 rounds makes revocation deterministic. A failed
    structure check consumes a submission, not a scored patience step.
    """
    def __init__(self):
        self.scored: list[Combination] = []
        self.revoked: set[str] = set()
        self.disqualified: set[Combination] = set()
        self.best: Combination | None = None
        self.stale = 0
        self.rounds = 0

    def valid(self, detector: Detector) -> bool:
        return self.revoked.isdisjoint(detector.labels)

    def _recompute(self) -> None:
        per_round: dict[int, Combination] = {}
        for pair in self.scored:
            if pair in self.disqualified or not self.valid(pair.detector):
                continue
            if pair.index not in per_round or pair.score > per_round[pair.index].score:
                per_round[pair.index] = pair
        self.best, self.stale = None, 0
        for pair in per_round.values():
            if self.best is None or pair.score > self.best.score:
                self.best, self.stale = pair, 0
            else:
                self.stale += 1

    def withdraw(self, versions) -> None:
        self.revoked.update(versions)
        self._recompute()

    def reject(self, pair: Combination) -> None:
        self.disqualified.add(pair)
        self._recompute()

    def submit(self, *pairs: Combination) -> None:
        if any(p.index != self.rounds + 1 for p in pairs):
            raise ValueError("pair does not belong to this submission")
        self.rounds += 1
        self.scored.extend(pairs)
        self._recompute()

    def history(self):
        return {"rounds": self.rounds, "stale": self.stale, "revoked_count": len(self.revoked),
                "combinations": [
                    {"round": pair.index, "score": pair.score, "code_sha256": pair.code_hash,
                     "model_sha256": pair.detector.sha256, "evidence_digest": pair.detector.digest,
                     "withdrawn": not self.valid(pair.detector), "replay_failed": pair in self.disqualified,
                     "best": pair == self.best}
                    for pair in self.scored]}

    def stop(self, config) -> str:
        if self.best is not None and self.best.score >= config.target_score:
            return "target_score"
        if self.stale >= config.patience:
            return "patience"
        if self.rounds >= config.max_rounds:
            return "max_rounds"
        return ""
