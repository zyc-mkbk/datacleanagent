"""Host-only K29 cell evaluation against clean raw CSVs, after predictions are sealed.

Run on a frozen graph_detection.zip, a host round's combined_predictions.csv,
or a sealed pure-graph detection directory (--blind). No model imports.
"""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from collections import Counter
from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import zipfile

JOINT_FIELDS = {"table", "raw_row_index", "column", "prediction", "decision_source",
                "graph_prediction", "repair_applied", "repaired_value"}
GRAPH_FIELDS = {"table", "raw_row_index", "column", "prediction", "dirty_score", "threshold"}


def need(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def rates(tp, fp, fn):
    return dict(precision=tp/(tp+fp) if tp+fp else None,
                recall=tp/(tp+fn) if tp+fn else None,
                f1=2*tp/(2*tp+fp+fn) if 2*tp+fp+fn else None)


def _reader(handle, required):
    reader = csv.DictReader(handle, strict=True)
    header = reader.fieldnames or []
    need(len(set(header)) == len(header) and required <= set(header), "Missing or duplicate CSV columns")
    for row in reader:
        need(None not in row and None not in row.values(), "Malformed CSV record")
        yield row


def _read_keys(split, field="hadm_id"):
    with (split / "keys.csv").open(encoding="utf-8-sig", newline="") as f:
        keys = [r[field] for r in _reader(f, {field})]
    need(keys and all(keys) and len(keys) == len(set(keys)), "Missing or duplicate split keys")
    return set(keys)


def _load_injections(log):
    updates, insertions, operations = {}, Counter(), Counter()
    fields = {"raw_file", "raw_row_index", "column", "clean_value", "dirty_value", "operation"}
    with log.open(encoding="utf-8-sig", newline="") as f:
        for row in _reader(f, fields):
            op = row["operation"]
            # Injection log rows index the original table from zero. Insertions follow their anchor.
            key = row["raw_file"], int(row["raw_row_index"])
            need(key[1] >= 0, "Negative injection anchor")
            if op in {"insert", "duplicate"}:
                insertions[key] += 1
            elif op == "cell_update":
                cell = (*key, row["column"])
                first = updates[cell][0] if cell in updates else row["clean_value"]
                updates[cell] = first, row["dirty_value"]
            else:
                raise ValueError("Unsupported injection operation")
            operations[op] += 1
    return updates, insertions, operations


def _tree_files(raw):
    files = sorted(raw.rglob("*"))
    need(raw.is_dir() and not any(p.is_symlink() for p in files), "Invalid raw input tree")
    return [p for p in files if p.is_file()]


def _raw_digest(raw, *, historical):
    """Match the historical Train seal or graph_replay.tree_sha256 exactly."""
    digest = hashlib.sha256()
    for p in _tree_files(raw):
        if historical and p.suffix != ".csv" or not historical and "__pycache__" in p.parts:
            continue
        digest.update(p.relative_to(raw).as_posix().encode())
        if historical:
            digest.update(bytes.fromhex(sha(p)))
        else:
            digest.update(b"\0")
            with p.open("rb") as stream:
                for block in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def _aligned_cells(dirty_root, clean_root, updates, added, audit):
    tables = [p.relative_to(dirty_root) for p in _tree_files(dirty_root) if p.suffix == ".csv"]
    clean_tables = [p.relative_to(clean_root) for p in _tree_files(clean_root) if p.suffix == ".csv"]
    need(tables and tables == clean_tables, "Clean and dirty table sets differ")
    audit["tables"] = len(tables)
    for rel in tables:
        file, table = rel.as_posix(), rel.with_suffix("").as_posix()
        with ((dirty_root / rel).open(encoding="utf-8-sig", newline="") as changed,
              (clean_root / rel).open(encoding="utf-8-sig", newline="") as original):
            dirty, clean = csv.reader(changed, strict=True), csv.reader(original, strict=True)
            header = next(clean, None)
            need(header and header == next(dirty, None), f"Header mismatch in {file}")
            columns = [c.strip() for c in header]
            need(all(columns) and len(set(columns)) == len(columns), f"Ambiguous header in {file}")
            physical = 0
            for index, gold in enumerate(clean):
                row = next(dirty, [])
                physical += 1
                need(len(gold) == len(row) == len(header), f"Missing or malformed row in {file}")
                for raw_col, column, before, after in zip(header, columns, gold, row):
                    change = updates.pop((file, index, raw_col), None)
                    if change is None:
                        need(before == after, f"Unlogged difference on original row in {file}")
                    else:
                        need(change == (before, after), f"Logged cell and raw inputs disagree in {file}")
                        audit["net_unchanged_logged_cells"] += int(before == after)
                    yield (table, physical, column), after, before
                for _ in range(added.pop((file, index), 0)):
                    row = next(dirty, [])
                    need(len(row) == len(header), f"Missing or malformed inserted row in {file}")
                    physical += 1
                    audit["added_rows"] += 1
                    audit["added_row_cells"] += len(row)
                    for column, value in zip(columns, row):
                        yield (table, physical, column), value, None
            need(next(dirty, None) is None, f"Unexplained rows in {file}")
    need(not updates and not added, "Injection log references cells or anchors outside the original tables")


def _joint_decision(row, old, charttime):
    graph, flag, source = row["graph_prediction"], row["prediction"], row["decision_source"]
    need(graph in {"0", "1"} and row["repair_applied"] in {"0", "1"}, "Invalid graph or repair flag")
    if source in {"agent_clean", "agent_error"}:
        need(flag == ("1" if source == "agent_error" else "0"), "Explicit decision disagrees with flag")
    elif source in {"graph_unreviewed", "graph_uncertain"}:
        need(not charttime and flag == graph, "Invalid graph fallback")
    else:
        need(charttime and source in {"agent_unreviewed", "agent_uncertain"} and flag == "",
             "Invalid abstention or decision source")
    applied = row["repair_applied"] == "1"
    value = row["repaired_value"]
    if applied:
        need(source == "agent_error" and value != old, "Repair must be an actual change with an error review")
    else:
        need(value == "", "Unchanged cell carries a repair value")
    return graph == "1", flag == "1", flag == "", applied, value


def _metrics(c, joint):
    n, pos = c["scored_cells"], c["errors"]
    gt, gf = c["graph_tp"], c["graph_fp"]
    pure = dict(tp=gt, fp=gf, fn=pos-gt, tn=n-pos-gf, **rates(gt, gf, pos-gt))
    result = dict(scored_original_cells=n, effective_injected_error_cells=pos, graph=pure)
    if not joint:
        return result
    ct, cf = c["combined_tp"], c["combined_fp"]
    abstain, abstain_pos = c["abstained"], c["abstained_error"]
    correct, attempts = c["correct_repairs"], c["attempted_repairs"]
    result.update(
        combined=dict(tp=ct, fp=cf, fn=pos-ct, tn=n-pos-cf-(abstain-abstain_pos),
                      **rates(ct, cf, pos-ct), abstained=abstain, abstained_on_error=abstain_pos,
                      abstained_on_clean=abstain-abstain_pos, decided=n-abstain,
                      coverage=(n-abstain)/n if n else None),
        repair=dict(tp=correct, fp=attempts-correct, fn=pos-correct, **rates(correct, attempts-correct, pos-correct),
                    attempted=attempts, wrong_new_value_on_error=c["wrong_repair"],
                    changed_previously_clean=c["misrepair"]),
        reviews=dict(alarms_rejected=c["rejected_correct"]+c["rejected_wrong"],
                     rejected_true_negatives=c["rejected_correct"], rejected_actual_errors=c["rejected_wrong"],
                     misses_added=c["added_correct"]+c["added_wrong"],
                     added_actual_errors=c["added_correct"], added_false_alarms=c["added_wrong"]),
    )
    return result


def score_split(dirty_split, clean_split, *, evidence=None, blind=None):
    """Score aligned original cells only. Both input streams must use native raw CSV order."""
    csv.field_size_limit(sys.maxsize)
    dirty, clean = Path(dirty_split).resolve(), Path(clean_split).resolve()
    aliases = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}
    need(dirty != clean and dirty.name in aliases and aliases[dirty.name] == aliases.get(clean.name),
         "Provide distinct dirty and clean directories for the same split")
    keys = _read_keys(dirty)
    need(keys == _read_keys(clean), "Dirty and clean admission sets differ")
    need((evidence is None) != (blind is None), "Select either a review evidence file or a sealed graph directory")
    log = dirty / "modification_log.csv"
    audit = Counter(added_rows=0, added_row_cells=0, net_unchanged_logged_cells=0)
    native_log = dirty / "mimic_native_error_log.csv"
    if dirty.parent.name.endswith("_mimicrawerror") or (dirty.parent / "mimic_native_error_build_report.json").is_file():
        need(native_log.is_file(), "Historical dataset is missing the native error provenance log")
    historical = native_log.is_file()
    provenance = {}
    if historical:
        if __package__:
            from .graph_mimicraw_truth import aligned_cells
        else:
            from graph_mimicraw_truth import aligned_cells
        operations = Counter()
        cells = aligned_cells(dirty, clean, operations, audit)
    else:
        updates, added, operations = _load_injections(log)
        audit["overwritten_update_records"] = operations["cell_update"] - len(updates)
        cells = ((key, old, gold, None, None) for key, old, gold in
                 _aligned_cells(dirty/"raw", clean/"raw", updates, added, audit))
    time_cells, other = Counter(), Counter()
    joint = evidence is not None
    meta, expected = {}, {}
    with ExitStack() as stack:
        if joint:
            path = Path(evidence)
            if path.suffix == ".zip":
                archive = stack.enter_context(zipfile.ZipFile(path))
                need(archive.namelist().count("combined_predictions.csv") == 1 and
                     archive.namelist().count("summary.json") == 1, "Missing or duplicate archive evidence member")
                expected = json.loads(archive.read("summary.json"))
                need(expected.get("evidence_schema_version") == 2 and
                     expected["raw_sha256"] == _raw_digest(dirty/"raw", historical=False),
                     "Frozen evidence schema or raw input identity mismatch")
                meta.update(model_sha256=expected["model_sha256"], raw_sha256=expected["raw_sha256"])
                stream = stack.enter_context(io.TextIOWrapper(archive.open("combined_predictions.csv"),
                                                             encoding="utf-8-sig", newline=""))
            else:
                stream = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))
        else:
            directory = Path(blind)
            path = directory / "predictions.csv"
            detection = read_json(directory / "detection_report.json")
            seal = read_json(directory.parent / "blind_seal.json")
            need(detection["status"] == "SUCCESS" and detection["labels_used"] is False and
                 seal["labels_used"] is False and seal["model_sha256"] == detection["model_sha256"] and
                 seal["predictions_sha256"] == sha(path) and
                 seal["raw_tables_digest"] == _raw_digest(dirty/"raw", historical=True),
                 "Sealed graph evidence identity mismatch")
            expected = {"cell_count": detection["observation_count"]}
            meta.update(model_sha256=seal["model_sha256"], threshold=seal["threshold"], raw_tables_digest=seal["raw_tables_digest"])
            stream = stack.enter_context(path.open(encoding="utf-8-sig", newline=""))
        evidence_rows = _reader(stream, JOINT_FIELDS if joint else GRAPH_FIELDS)
        for key, old, gold, source, logged_gold in cells:
            row = next(evidence_rows, None)
            need(row is not None and (row["table"], int(row["raw_row_index"]), row["column"]) == key,
                 "Missing, unordered or incorrect evidence coordinate")
            charttime = key[0] == "icu/chartevents" and key[2] == "charttime"
            if joint:
                graph, flag, abstain, applied, value = _joint_decision(row, old, charttime)
                audit["all_changed_cells"] += applied
            else:
                score, threshold = float(row["dirty_score"]), float(row["threshold"])
                graph = score >= threshold
                need(math.isfinite(score) and 0 <= score <= 1 and threshold == meta["threshold"] and
                     row["prediction"] == str(int(graph)), "Invalid sealed graph decision")
            if gold is None:
                continue
            if source or logged_gold is not None:
                for name, target in ((source, gold), ("modification_log_non_native_cell_update", logged_gold)):
                    if name is None or target is None or target == old:
                        continue
                    source_counts = provenance.setdefault(name, Counter())
                    source_counts["positive_cells"] += 1
                    source_counts["graph_detected"] += graph
                    if joint:
                        source_counts["combined_detected"] += flag
                        source_counts["correctly_repaired"] += applied and value == target
            c = time_cells if charttime else other
            wrong = gold != old
            c["scored_cells"] += 1
            if wrong:
                c["errors"] += 1
            if graph:
                c["graph_tp" if wrong else "graph_fp"] += 1
            if joint:
                if abstain:
                    c["abstained"] += 1
                    c["abstained_error"] += wrong
                elif flag:
                    c["combined_tp" if wrong else "combined_fp"] += 1
                    if not graph:
                        c["added_correct" if wrong else "added_wrong"] += 1
                elif graph:
                    c["rejected_wrong" if wrong else "rejected_correct"] += 1
                if applied:
                    c["attempted_repairs"] += 1
                    if value == gold:
                        c["correct_repairs"] += 1
                    else:
                        c["wrong_repair" if wrong else "misrepair"] += 1
        need(next(evidence_rows, None) is None, "Extra evidence coordinates")
    total = time_cells + other
    n = total["scored_cells"] + audit["added_row_cells"]
    need("cell_count" not in expected or expected["cell_count"] == n, "Reported cell count mismatch")
    need("changed_count" not in expected or expected["changed_count"] == audit["all_changed_cells"],
         "Reported repair count mismatch")
    result = dict(status="PASS", split=aliases[dirty.name], admissions=len(keys), total_observations=n,
                operations=dict(operations), alignment=dict(audit), evidence_mode="reviewed" if joint else "pure_graph",
                evidence_sha256=sha(path), injection_log_sha256=sha(log), **meta,
                groups={name: _metrics(counts, joint) for name, counts in
                        (("all", total), ("icu_chartevents_charttime", time_cells), ("other", other))})
    if historical:
        for counts in provenance.values():
            denominator = counts["positive_cells"]
            counts["graph_recall"] = counts["graph_detected"] / denominator
            if joint:
                counts["combined_recall"] = counts["combined_detected"] / denominator
                counts["repair_recall_exact_string"] = counts["correctly_repaired"] / denominator
        result.update(native_log_sha256=sha(native_log), source_positive_counts=provenance,
                      truth_contract="Original raw string against aligned pre-injection raw, overridden by native repaired_value. "
                                     "Physical insertions are audited and excluded. Reconstructed row markers do not shift coordinates. "
                                     "Non-native logged cell targets are reported independently and can overlap the other positive sets.")
        for group in result["groups"].values():
            group["effective_error_cells"] = group.pop("effective_injected_error_cells")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dirty-split", required=True, type=Path)
    parser.add_argument("--clean-split", required=True, type=Path)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--evidence", type=Path, help="Frozen graph_detection.zip or host combined_predictions.csv")
    source.add_argument("--blind", type=Path, help="Historical sealed graph inference directory (graph metrics only)")
    parser.add_argument("--output", required=True, type=Path, help="New aggregate JSON report")
    args = parser.parse_args()
    os.umask(0o077)
    if args.output.exists():
        parser.error("output already exists")
    result = score_split(args.dirty_split, args.clean_split, evidence=args.evidence, blind=args.blind)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=args.output.parent, encoding="utf-8") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
        f.flush()
        os.link(f.name, args.output)
    print(json.dumps(result["groups"]["all"], allow_nan=False))


if __name__ == "__main__":
    main()
