"""Host-only coordinate alignment for the historical K29 mimicrawerror two-layer data."""
import csv
from decimal import Decimal, InvalidOperation
import itertools
from pathlib import Path
import sqlite3
import tempfile


def check(ok, message):
    if not ok:
        raise ValueError(message)


def same_number(a, b):
    if a == b:
        return True
    try:
        x, y = Decimal(a), Decimal(b)
        return x.is_finite() and y.is_finite() and x == y
    except InvalidOperation:
        return False


def rows(path, fields):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        check(fields <= set(reader.fieldnames or []) and len(set(reader.fieldnames)) == len(reader.fieldnames),
              "invalid historical error log schema")
        for row in reader:
            check(None not in row and None not in row.values(), "malformed historical error log record")
            yield row


def _log_records(dirty, native, operations):
    required = {"raw_file", "raw_row_index", "operation", "column", "clean_value", "dirty_value", "source_error_id"}
    seen_native = set()
    for row in rows(dirty / "modification_log.csv", required):
        path, idx, col = row["raw_file"], int(row["raw_row_index"]), row["column"]
        op, clean, old = row["operation"], row["clean_value"], row["dirty_value"]
        check(idx >= 0 and op in ("insert", "duplicate", "cell_update"), "invalid historical operation")
        operations[op] += 1
        key = path, idx, col
        if key in native:
            source = native[key]
            check(op == "cell_update" and row["source_error_id"] == source["source_error_id"] and
                  same_number(old, source["raw_dirty_value"]) and clean == source["repaired_value"] and
                  key not in seen_native, "native provenance disagrees with modification log")
            seen_native.add(key)
        # The reconstructed Train/Val files mark unmatched projected keys this
        # way. They refer to a physical original row, not an inserted copy.
        if op == "duplicate" and col == "(row)" and old == "(extra_row)":
            op = "reconstructed_row_marker"
        yield path, idx, col, op, clean, old
    check(set(native) == seen_native, "native provenance not present in modification log")


def aligned_cells(dirty, clean, operations, audit):
    """Yield raw 1-based coordinates and exact Gold strings for original cells.

    Historical source logs are indexed on disk; only the current original row
    and the small native-error ledger need to fit in memory.
    """
    nat_fields = {"source_error_id", "split", "raw_file", "raw_row_index", "column", "raw_dirty_value",
                  "repaired_value", "detection_mode", "also_had_injection"}
    native = {}
    for row in rows(dirty / "mimic_native_error_log.csv", nat_fields):
        key = row["raw_file"], int(row["raw_row_index"]), row["column"]
        check(key not in native and key[1] >= 0 and row["split"] == dirty.name and
              row["also_had_injection"] in ("yes", "no"), "ambiguous native coordinates")
        native[key] = row
    audit["native_ledger_cells"] = len(native)
    audit["native_with_historical_injection"] = sum(r["also_had_injection"] == "yes" for r in native.values())
    left, right = dirty / "raw", clean / "raw"
    check(all(root.is_dir() and not any(p.is_symlink() for p in root.rglob("*")) for root in (left, right)),
          "invalid raw input tree")
    tables = sorted(p.relative_to(left) for p in left.rglob("*.csv"))
    check(tables and tables == sorted(p.relative_to(right) for p in right.rglob("*.csv")), "raw table sets differ")
    audit["tables"] = len(tables)
    with tempfile.TemporaryDirectory(prefix="graph-mimicraw-score-") as tmp:
        db = sqlite3.connect(str(Path(tmp) / "coordinates.sqlite"))
        try:
            db.execute("PRAGMA journal_mode=OFF")
            db.execute("CREATE TABLE records(file TEXT, idx INTEGER, col TEXT, op TEXT, gold TEXT, old TEXT)")
            db.executemany("INSERT INTO records VALUES(?,?,?,?,?,?)", _log_records(dirty, native, operations))
            db.execute("CREATE INDEX records_order ON records(file, idx)")
            check({f for f, in db.execute("SELECT DISTINCT file FROM records")} <= {p.as_posix() for p in tables},
                  "log names a missing raw table")
            for table in tables:
                path = table.as_posix()
                table_id = table.with_suffix("").as_posix()
                cursor = db.execute("SELECT idx, col, op, gold, old FROM records WHERE file=? ORDER BY idx, rowid", (path,))
                events = itertools.groupby(cursor, key=lambda r: r[0])
                pending = next(events, None)
                with ((left / table).open(encoding="utf-8-sig", newline="") as changed,
                      (right / table).open(encoding="utf-8-sig", newline="") as baseline):
                    a, b = csv.reader(changed, strict=True), csv.reader(baseline, strict=True)
                    header = next(a, None)
                    check(header and header == next(b, None) and len(header) == len(set(header)), "raw column mismatch")
                    physical = 0
                    for idx, cleanrow in enumerate(b):
                        rawrow = next(a, [])
                        check(len(rawrow) == len(cleanrow) == len(header), "unaligned original row in " + path)
                        physical += 1
                        updates, insertions, marker = {}, [], False
                        if pending and pending[0] == idx:
                            for _, col, op, gold, old in pending[1]:
                                if op == "reconstructed_row_marker":
                                    marker = True
                                    audit["reconstructed_row_markers"] += 1
                                elif op in ("duplicate", "insert"):
                                    insertions.append(op)
                                else:
                                    check(col in header, "logged cell names a missing column")
                                    audit["overwritten_update_records"] += int(col in updates)
                                    updates[col] = (gold, old)
                            pending = next(events, None)
                        for col, old, before in zip(header, rawrow, cleanrow):
                            key = path, idx, col
                            item, entry = native.get(key), updates.get(col)
                            target, source = before, None
                            if entry:
                                check((same_number(old, entry[1]) if item else old == entry[1]),
                                      "logged dirty value disagrees with physical raw in " + path)
                            if not entry and col in {"subject_id", "labevent_id", "emar_id", "poe_id", "note_id"}:
                                check(old == before, "row identity disagrees with pre-injection raw in " + path)
                            if item:
                                target = item["repaired_value"]
                                source = "native_example" if item["detection_mode"] == "T2_injected_example" else "native"
                                if item["also_had_injection"] == "yes":
                                    source = "native_with_historical_injection"
                            elif old != before:
                                if entry and entry[0] == before:
                                    source = "injection_verified_against_clean_raw"
                                else:
                                    source = "raw_difference_without_matching_cell_log"
                            if entry and not item:
                                audit["cell_log_gold_disagrees_with_baseline"] += int(entry[0] != before)
                            if entry:
                                audit["net_unchanged_logged_cells"] += int(target == old)
                            if marker and old != before:
                                audit["differing_cells_on_reconstructed_row_markers"] += 1
                            yield ((table_id, physical, col.strip()), old, target,
                                   source, entry[0] if entry and not item else None)
                        # The builder writes all duplicates, then all generated inserts for this anchor.
                        for op in sorted(insertions):
                            extra = next(a, [])
                            check(len(extra) == len(header), "missing structural row in " + path)
                            # Some overlays rewrite an original cell after injection.
                            # Validate stable fields of a physical duplicate against
                            # its anchor; the native overlay changes value/valuenum.
                            if op == "duplicate":
                                changed_native = (path, idx, "valuenum") in native
                                check(all(x == y or (changed_native and c in ("value", "valuenum"))
                                          for c, x, y in zip(header, extra, rawrow)), "duplicate anchor mismatch")
                            physical += 1
                            audit["added_rows"] += 1
                            audit["physical_" + op + "_rows"] += 1
                            audit["added_row_cells"] += len(header)
                            for col, old in zip(header, extra):
                                yield (table_id, physical, col.strip()), old, None, None, None
                    check(pending is None and next(a, None) is None, "unexplained rows or log coordinates in " + path)
        finally:
            db.close()
