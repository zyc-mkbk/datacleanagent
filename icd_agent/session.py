"""One immutable consultation per round. Only the caller can adopt; only the host can freeze."""

import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from .replay import digest, verified
from .review import assess

DECISIONS = {"supported": "include", "unsupported": "exclude"}


def _write_once(path, write):
    # Link a complete file without replacing a previous result from another worker.
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, newline="") as stream:
        write(stream)
        stream.flush()
        os.link(stream.name, path)


def _save(path, kind, **fields):
    data = dict(kind=kind, utc=datetime.now(timezone.utc).isoformat(), **fields)
    packet = dict(data=data, sha256=digest(data))
    _write_once(path, lambda f: json.dump(packet, f, ensure_ascii=False, indent=2))
    return packet


def _export(stream, rows):
    fields = ["id", "version", "code", "title", "direction", "mapping_status", "candidates",
              "candidate_scope", "verdict", "reason", "gem_lines_flags"]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    for row in rows:
        refs = [f"{e['line']}:{e['flags']}" for g in row["evidence"] for e in g["entries"]]
        writer.writerow({**row, "candidates": "|".join(row["candidates"]), "gem_lines_flags": "|".join(refs)})


class Consultation:
    """Host binds phase and a fresh output directory. No model-provided paths."""

    def __init__(self, directory, phase, *, gem=None):
        if phase not in ("dev", "val"):
            raise ValueError("知识查询和采纳只允许用于 dev/val")
        self.directory = Path(directory)
        self.phase = phase
        self.gem = gem

    def request(self, definition, candidates):
        result = assess(definition, candidates, gem=self.gem)
        return self._record(result, "local")

    def _record(self, result, route):
        self.directory.mkdir(mode=0o700, parents=True, exist_ok=False)
        _write_once(self.directory / "codes.csv", lambda f: _export(f, result["rows"]))
        return _save(self.directory / "request.json", "request-v1", phase=self.phase, route=route, **result)

    def _request(self, request_sha256):
        if not isinstance(request_sha256, str):
            raise ValueError("请提供对应请求的摘要")
        data = verified(self.directory / "request.json", "request-v1", request_sha256)
        if data["phase"] != self.phase:
            raise ValueError("请求与采纳阶段不匹配")
        return data

    @staticmethod
    def _rules(request, selected):
        if (not isinstance(selected, list) or not all(isinstance(s, str) for s in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("请提供不重复的行标识列表")
        allowed = {r["id"]: DECISIONS[r["verdict"]] for r in request["rows"]
                   if r["verdict"] in DECISIONS}
        if set(selected) - allowed.keys():
            raise ValueError("不能采纳待复核项或未查询的编码")
        return {key: allowed[key] for key in sorted(selected)}

    def adopt(self, request_sha256, selected):
        request = self._request(request_sha256)
        rules = self._rules(request, selected)
        return _save(self.directory / "adoption.json", "adoption-v1", phase=self.phase,
                     request_sha256=request_sha256, rules=rules,
                     not_adopted=[r["id"] for r in request["rows"] if r["id"] not in rules])

    def freeze(self, adoption_sha256):
        if not isinstance(adoption_sha256, str):
            raise ValueError("请提供已采纳记录的摘要")
        adoption = verified(self.directory / "adoption.json", "adoption-v1", adoption_sha256)
        request = self._request(adoption["request_sha256"])
        rules = self._rules(request, list(adoption["rules"]))
        if self.phase != adoption["phase"] or rules != adoption["rules"] or not rules:
            raise ValueError("需要本阶段已确认且非空的采纳记录")
        # Re-derive from the official version before sealing, rather than trusting an edited table.
        checked = assess(request["definition"], request["requested"], gem=self.gem)
        if any(request[k] != value for k, value in checked.items()):
            raise ValueError("审核记录与固定词表不符")
        return _save(self.directory / "frozen.json", "frozen-v1", phase=self.phase,
                     request_sha256=adoption["request_sha256"], adoption_sha256=adoption_sha256,
                     definition=request["definition"], provenance=request["provenance"],
                     policy=request["policy"], rules=rules,
                     evidence=[r for r in request["rows"] if r["id"] in rules])
