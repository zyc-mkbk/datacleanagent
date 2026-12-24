"""Host-only MIMIC final truth. All coordinates are derived from the two raw trees."""
from __future__ import annotations

from collections import Counter
import csv
from decimal import Decimal, InvalidOperation
from itertools import groupby, zip_longest
import json
from pathlib import Path
import sys

from scoring.graph_mimicraw_truth import same_number
from scoring.score_joint_cells import _read_keys, _reader, _tree_files, need

CHART = "icu/chartevents"
OUTPUTS = {
    "hosp/patients": "demographics", "hosp/admissions": "admissions",
    "hosp/diagnoses_icd": "diagnoses", "hosp/procedures_icd": "procedures",
    "hosp/prescriptions": "medications", "hosp/labevents": "labs",
    "note/discharge": "multimodal/notes", CHART: CHART, "icu/icustays": "icu/icustays",
    "icu/inputevents": "icu/inputevents", "icu/outputevents": "icu/outputevents",
}
N18_DATASETS = {"N18_ckd_ED_v2_rawerror_mimicraw_test1.6pct_490M",
                "N18_ckd_ED_v2_rawerror_mimicraw_test4.7pct_490M"}
N18_OUTPUTS = {**OUTPUTS, "ed/edstays": "multimodal/edstays",
               **{"ed/" + table: "multimodal/ed_" + table
                  for table in ("diagnosis", "medrecon", "pyxis", "triage", "vitalsign")}}
ICU_OUTPUTS = {name: path for name, path in OUTPUTS.items() if name != "note/discharge"}
ICU_OUTPUTS.update({"ecg/record_list": "multimodal/ecg_manifest",
                    "ecg/machine_measurements": "multimodal/ecg_measurements"})
I48_DATASETS = {"I48_atrial_fibrillation_v2_rawerror_mimicraw2_test1.6pct_411M",
                "I48_atrial_fibrillation_v2_rawerror_mimicraw2_test4.7pct_411M"}
ICU5000_DATASETS = {"icu_5000_v2_rawerror_test1.6pct_614M_mimicrawerror",
                    "icu_5000_v2_rawerror_test4.7pct_614M_mimicrawerror"}
NUMERIC = {(CHART, "valuenum"), ("icu/inputevents", "amount")}
SPLITS = {"train": "train", "val": "validation", "validation": "validation", "test": "test"}


def _header(reader):
    columns = [x.strip() for x in next(reader, [])]
    need(columns and all(columns) and len(set(columns)) == len(columns), "Invalid or duplicate headers")
    return columns


def _native(split):
    ledger = {}
    fields = {"raw_file", "raw_row_index", "split", "column", "raw_dirty_value", "repaired_value"}
    path = split / "mimic_native_error_log.csv"
    need(path.is_file() and not path.is_symlink(), "Missing native error ledger")
    with path.open(encoding="utf-8-sig", newline="") as f:
        for entry in _reader(f, fields):
            i = int(entry["raw_row_index"])
            need(entry["raw_file"] == CHART + ".csv" and entry["column"] == "valuenum"
                 and SPLITS.get(entry["split"]) == SPLITS[split.name] and i >= 0 and i not in ledger,
                 "Inconsistent native coordinates")
            try:
                valid = Decimal(entry["repaired_value"]).is_finite()
            except InvalidOperation:
                valid = False
            need(valid, "Invalid native repair target")
            ledger[i] = entry
    build = split.parent / "mimic_native_error_build_report.json"
    if build.is_file():
        metadata = json.loads(build.read_bytes())
        if split.parent.name in I48_DATASETS:
            report = metadata["splits"][SPLITS[split.name]]
            count = report["logged"]
        elif split.parent.name in N18_DATASETS:
            report = metadata["splits"][SPLITS[split.name]]
            count = report["logged"]
            need(count == report["n_native_entries_in_log"], "N18 native report is inconsistent")
        else:
            report = metadata[SPLITS[split.name]]
            count = report["logged"] if split.name == "test" else report["injected_examples"]["injected"]
        need(len(ledger) == count, "Incomplete native error ledger")
    return ledger


def _chart_rows(raw, clean, header, native, audit):
    """Preserve input order. Resolve copies only within a verified run of stable fields."""
    item, value, number = (header.index(k) for k in ("itemid", "value", "valuenum"))
    stable = [header.index(k) for k in ("subject_id", "hadm_id", "caregiver_id", "storetime", "valueuom", "warning")
              if k in header]
    # The injector prefixes item codes with 99, copies rows immediately after
    # their anchor, then inserts cloned feature rows with a reserved item code.
    def key(row):
        code = row[item]
        if len(code) == 8 and code.startswith("99") and code.isdigit():
            code = code[2:]
        return (code, *(row[i] for i in stable))

    def physical():
        previous = None
        for row in raw:
            if row[item] == "999001":
                need(previous is not None and row[value] == "1" and all(
                    x == y for i, (x, y) in enumerate(zip(previous, row)) if i not in (item, value, number)),
                    "Invalid inserted chart row")
                yield key(previous), row, True
            else:
                yield key(row), row, False
            previous = row

    n = 0
    groups = groupby(physical(), lambda entry: entry[0])
    for changed, original in zip_longest(groups, groupby(clean, key)):
        need(changed and original and changed[0] == original[0], "Unmatched chart row identity")
        block, base = list(changed[1]), list(original[1])
        data = [r for _, r, inserted in block if not inserted]
        need(len(data) >= len(base), "Missing original chart row")
        matches = range(len(base))
        ties = {}
        if len(data) > len(base):
            # One copy at most per anchor. A later native overlay can change
            # value/valuenum on the original alone. Track a valid path and
            # every alternative position per original, without enumerating paths.
            paths = {0: ((), ())}
            positions = [i for i, entry in enumerate(block) if not entry[2]]
            for j, before in enumerate(base):
                next_paths = {}
                entry = native.get(n+j)
                for pos, (prefix, possible) in paths.items():
                    if pos >= len(data):
                        continue
                    row = data[pos]
                    if entry:
                        if not same_number(row[number], entry["raw_dirty_value"]):
                            continue
                    elif row[value] != before[value]:
                        continue
                    copy = pos+1 < len(data) and positions[pos]+1 == positions[pos+1] and (row == data[pos+1] or (entry and
                        all(x == y for k, (x, y) in enumerate(zip(row, data[pos+1])) if k not in (value, number))))
                    for end in range(pos+1, pos+2+int(bool(copy))):
                        left = len(base)-j-1
                        if left <= len(data)-end <= 2*left:
                            options = possible + ({pos},)
                            if end in next_paths:
                                options = tuple(a | b for a, b in zip(options, next_paths[end][1]))
                            next_paths[end] = (prefix + (pos,), options)
                paths = next_paths
            need(len(data) in paths, "Invalid chart copy placement")
            matches, options = paths[len(data)]
            # Distinct chart times can collapse to the same corrupted value.
            # The scorer must also verify identical decisions on all tied rows.
            for choices in options:
                if len(choices) > 1:
                    need(all(data[i] == data[min(choices)] for i in choices), "Ambiguous chart anchor")
                    audit["indistinguishable_anchors"] += 1
                    shared = {}
                    for i in choices:
                        ties.setdefault(i, []).append(shared)
        aligned = dict(zip(matches, base))
        pos = 0
        for _, row, inserted in block:
            if inserted:
                audit["inserted_rows"] += 1
                yield row, None, ()
                continue
            before = aligned.get(pos)
            pos += 1
            if before is None:
                audit["duplicate_rows"] += 1
            else:
                need(row[value] == before[value] or n in native, "Chart value anchor mismatch")
                n += 1
            yield row, before, ties.get(pos-1, ())


def _aligned(raw, clean, table, columns, native, audit):
    def checked(reader):
        for row in reader:
            need(len(row) == len(columns), "Malformed raw record in " + table)
            yield row
    a, b = checked(raw), checked(clean)
    if table == CHART and {"value", "valuenum", "itemid"} <= set(columns):
        pairs = _chart_rows(a, b, columns, native, audit)
    else:
        pairs = ((r, g, ()) for r, g in zip(a, b, strict=True))
    stable = [columns.index(k) for k in ("subject_id", "labevent_id", "emar_id", "poe_id", "note_id")
              if k in columns and table != CHART]
    index = 0
    for row, gold, ties in pairs:
        if gold is None:
            audit["added_rows"] += 1
            audit["added_row_cells"] += len(row)
        else:
            need(all(row[j] == gold[j] for j in stable), "Original row identity mismatch in " + table)
            if table == CHART and index in native:
                entry = native.pop(index)
                j = columns.index("valuenum")
                need(same_number(row[j], entry["raw_dirty_value"]), "Native dirty value mismatch")
                for name in ("subject_id", "hadm_id", "stay_id", "charttime", "itemid"):
                    if entry.get(name):
                        need(name in columns and gold[columns.index(name)] == entry[name], "Native key mismatch")
                gold[j] = entry["repaired_value"]
            index += 1
        yield row, gold, ties


def aligned_tables(dirty: Path, clean: Path, reference: Path, audit: Counter):
    """Consume each table's row iterator before moving to the next one."""
    csv.field_size_limit(sys.maxsize)
    need(dirty != clean and dirty.name in SPLITS and SPLITS[dirty.name] == SPLITS.get(clean.name),
         "Expected distinct dirty and clean roots of the same split")
    icu = dirty.parent.name in ICU5000_DATASETS
    need(icu or not dirty.parent.name.startswith("icu_5000_v2_rawerror_"), "Unknown ICU5000 tier")
    n18 = dirty.parent.name in N18_DATASETS
    need(n18 or not dirty.parent.name.startswith("N18_ckd_ED_v2_"), "Unknown N18 tier")
    i48 = dirty.parent.name in I48_DATASETS
    need(i48 or not dirty.parent.name.startswith("I48_atrial_fibrillation_"), "Unknown I48 tier")
    # Both ECG cohorts export the same files. I48 splits by patient, ICU5000 by ICU stay.
    outputs = N18_OUTPUTS if n18 else ICU_OUTPUTS if (icu or i48) else OUTPUTS
    key = "subject_id" if (n18 or i48) else "stay_id" if icu else "hadm_id"
    keys = _read_keys(dirty, key)
    need(keys == _read_keys(clean, key), "Dirty and clean split keys differ")
    audit["subjects" if (n18 or i48) else "stays" if icu else "admissions"] = len(keys)
    native = _native(dirty)
    audit["native_ledger_cells"] = len(native)

    def tables(split):
        root = split / "raw"
        return [p.relative_to(root) for p in _tree_files(root) if p.suffix == ".csv"]
    files = tables(dirty)
    need(files and files == tables(clean), "Original table sets differ")
    standard = dirty.parent.name.startswith("K29_") and dirty.parent.name.endswith("_mimicrawerror")
    if standard or icu or n18 or i48:
        need(set(outputs) <= {f.with_suffix("").as_posix() for f in files}, "Missing MIMIC source tables")
    audit["tables"] = len(files)
    for file in files:
        name = file.with_suffix("").as_posix()
        with ((dirty / "raw" / file).open(encoding="utf-8-sig", newline="") as src,
              (clean / "raw" / file).open(encoding="utf-8-sig", newline="") as baseline):
            raw, original = csv.reader(src, strict=True), csv.reader(baseline, strict=True)
            header = _header(raw)
            need(header == _header(original), "Original table schema mismatch")
            included = set()
            if name in outputs:
                target = reference / (outputs[name] + ".csv")
                need(target.is_file() and not target.is_symlink(), "Missing expected reference header")
                with target.open(encoding="utf-8-sig", newline="") as f:
                    included = set(_header(csv.reader(f, strict=True))) & set(header)
                need(included, "No source columns in reference")
                audit["mapped_tables"] += 1
                audit["mapped_columns"] += len(included)
            yield name, header, included, _aligned(raw, original, name, header, native, audit)
    if standard:
        need(audit["mapped_columns"] == 77, "Incomplete K29 deliverable fields")
    if i48:
        need(audit["mapped_tables"] == 12 and audit["mapped_columns"] == 106,
             "Incomplete I48 source columns in deliverables")
    if icu:
        need(audit["mapped_tables"] == 12 and audit["mapped_columns"] == 107,
             "Incomplete ICU5000 source columns in deliverables")
    if n18:
        need(audit["mapped_tables"] == 17 and audit["mapped_columns"] == 130,
             "Incomplete N18 source columns in deliverables")
    need(not native and audit["mapped_columns"], "Unresolved native cells or empty scoring scope")
