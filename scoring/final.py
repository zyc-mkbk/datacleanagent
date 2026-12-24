"""Score explicit script decisions on deliverable MIMIC source cells, without a model or replay."""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, closing
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import sqlite3
import tempfile
import zipfile

from scoring.final_truth import CHART, NUMERIC, SPLITS, aligned_tables
from scoring.graph_mimicraw_truth import same_number
from scoring.score_joint_cells import (JOINT_FIELDS, _joint_decision, _raw_digest, _reader,
                                       need, rates, sha)


def _joint(stream, audit):
    records = _reader(stream, JOINT_FIELDS)

    def reviews(table, index, columns, raw):
        alarms = {}
        for col, old in zip(columns, raw):
            r = next(records, None)
            need(r and (r["table"], int(r["raw_row_index"]), r["column"]) == (table, index, col),
                 "Missing or unordered evidence coordinate")
            _, _, _, applied, new = _joint_decision(r, old, table == CHART and col == "charttime")
            if r["decision_source"] == "agent_error":
                alarms[col] = new if applied else old
                audit["all_changed_cells"] += int(applied)
        return alarms
    return reviews, records


def _script(stack, archive, path, audit):
    """Index sparse standalone reviews on private temporary storage, regardless of row order."""
    need(sorted(archive.namelist()) == ["execution.json", "reviews.csv"], "Invalid script archive")
    info = json.loads(archive.read("execution.json"))
    need(info["mode"] == "cpu_script_no_graph" and info["result"] and info["result"] ==
         {p.relative_to(path.parent).as_posix(): sha(p) for p in path.parent.rglob("*.csv")},
         "Script results differ from archived hashes")
    with archive.open("reviews.csv") as binary:
        need(hashlib.file_digest(binary, "sha256").hexdigest() == info["reviews_sha256"],
             "Script evidence hash mismatch")
    tmp = stack.enter_context(tempfile.TemporaryDirectory(prefix="final-reviews-"))
    db = stack.enter_context(closing(sqlite3.connect(str(Path(tmp) / "reviews.sqlite"))))
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("CREATE TABLE flags(t TEXT,r INTEGER,c TEXT,old TEXT,new TEXT,PRIMARY KEY(t,r,c)) WITHOUT ROWID")

    def errors():
        with archive.open("reviews.csv") as binary, io.TextIOWrapper(binary, encoding="utf-8-sig", newline="") as f:
            reader = csv.reader(f, strict=True)
            header = next(reader, [])
            need(len(header) == len(set(header)), "Duplicate review columns")
            indexes = [header.index(k) for k in ("table", "raw_row_index", "column", "decision",
                                                 "original_value", "repaired_value", "repair_confirmed")]
            for row in reader:
                need(len(row) == len(header), "Malformed script review")
                table, index, col, decision, old, new, change = (row[i] for i in indexes)
                need(decision in {"clean", "uncertain", "error"} and change == str(int(old != new))
                     and (decision == "error" or old == new), "Unconfirmed script edit")
                if decision == "error":
                    yield table, int(index), col, old, new
    with db:
        db.executemany("INSERT INTO flags VALUES (?,?,?,?,?)", errors())
    records = iter(db.execute("SELECT * FROM flags ORDER BY t,r,c"))
    pending = next(records, None)

    def reviews(table, index, columns, raw):
        nonlocal pending
        alarms = {}
        while pending is not None and pending[:2] == (table, index):
            col, old, new = pending[2:]
            need(col in columns and raw[columns.index(col)] == old, "Script evidence differs from input")
            alarms[col] = new
            audit["all_changed_cells"] += int(old != new)
            pending = next(records, None)
        return alarms

    def remaining():
        if pending is not None:
            yield pending
    return reviews, remaining()


def _metrics(c):
    pos, tp, fp = c["errors"], c["detected"], c["false_alarms"]
    ok, edits = c["correct"], c["attempts"]
    return dict(scored_original_cells=c["scored"], effective_error_cells=pos,
                detection=dict(tp=tp, fp=fp, fn=pos-tp, tn=c["scored"]-pos-fp, **rates(tp, fp, pos-tp)),
                repair=dict(tp=ok, fp=edits-ok, fn=pos-ok, attempted=edits, wrong_new_value_on_error=c["wrong"],
                            changed_previously_clean=c["misrepair"], **rates(ok, edits-ok, pos-ok)))


def score_final(dirty_split, clean_split, *, evidence, reference=None):
    """The same host-only scoring loop consumes feedback CSV, sealed graph or CPU script reviews."""
    dirty, clean, path = (Path(p).resolve() for p in (dirty_split, clean_split, evidence))
    ref = Path(reference).resolve() if reference is not None else dirty / "reference"
    need(ref == dirty / "reference", "Use the standard reference for this split")
    audit = Counter(added_rows=0, added_row_cells=0, all_changed_cells=0)
    totals, expected = Counter(), {}
    meta = {"evidence_mode": "combined_predictions"}
    with ExitStack() as stack:
        if path.suffix == ".zip":
            archive = stack.enter_context(zipfile.ZipFile(path))
            if "reviews.csv" in archive.namelist():
                meta["evidence_mode"] = "script_reviews"
                reviews, remaining = _script(stack, archive, path, audit)
            else:
                need(sorted(archive.namelist()) == ["combined_predictions.csv", "summary.json"],
                     "Invalid graph archive")
                expected = json.loads(archive.read("summary.json"))
                need(expected["evidence_schema_version"] == 2
                     and expected["raw_sha256"] == _raw_digest(dirty / "raw", historical=False),
                     "Invalid graph evidence or raw inputs")
                meta.update(model_sha256=expected["model_sha256"], raw_sha256=expected["raw_sha256"])
                stream = stack.enter_context(io.TextIOWrapper(archive.open("combined_predictions.csv"),
                                                             encoding="utf-8-sig", newline=""))
                reviews, remaining = _joint(stream, audit)
        else:
            reviews, remaining = _joint(stack.enter_context(path.open(encoding="utf-8-sig", newline="")), audit)
        observations = 0
        for table, columns, included, rows in aligned_tables(dirty, clean, ref, audit):
            fields = [(i, col, (table, col) in NUMERIC) for i, col in enumerate(columns) if col in included]
            for index, (raw, gold, ties) in enumerate(rows, 1):
                observations += len(raw)
                alarms = reviews(table, index, columns, raw)
                for tie in ties:
                    decisions = {k: v for k, v in alarms.items() if k in included}
                    need(tie.setdefault("decisions", decisions) == decisions, "Ambiguous chart reviews")
                if gold is None:
                    continue
                totals["scored"] += len(fields)
                if not fields or (not alarms and raw == gold):
                    continue
                for i, col, numeric in fields:
                    old, target = raw[i], gold[i]
                    wrong = old != target and not (numeric and same_number(old, target))
                    if wrong:
                        totals["errors"] += 1
                    if col not in alarms:
                        continue
                    totals["detected" if wrong else "false_alarms"] += 1
                    new = alarms[col]
                    if new == old or (numeric and same_number(old, new)):
                        continue
                    totals["attempts"] += 1
                    if new == target or (numeric and same_number(new, target)):
                        totals["correct"] += 1
                    else:
                        totals["wrong" if wrong else "misrepair"] += 1
        need(next(remaining, None) is None, "Extra evidence coordinates")
        if expected:
            need(expected["cell_count"] == observations and expected["changed_count"] == audit["all_changed_cells"],
                 "Frozen cell or change count mismatch")
    return dict(status="PASS", caliber="final", split=SPLITS[dirty.name], total_observations=observations,
                alignment=dict(audit), evidence_sha256=sha(path), native_log_sha256=sha(dirty / "mimic_native_error_log.csv"),
                groups={"all": _metrics(totals)}, **meta)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dirty-split", "clean-split", "evidence", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        parser.error("output already exists")
    result = score_final(args.dirty_split, args.clean_split, evidence=args.evidence)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.flush()
        os.link(f.name, args.output)
    print(json.dumps(result["groups"]["all"], allow_nan=False))


if __name__ == "__main__":
    main()
