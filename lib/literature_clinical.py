"""Read-only clinical tool adapters. Inputs are a bounded CSV sample from the caller."""

from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
from math import isfinite
from pathlib import Path
import sqlite3


_VENDOR = Path(__file__).with_name("literature_vendor")
_MAX_BINS = 256
_MAX_EXAMPLES = 8


def _columns(rows: list[dict[str, str]], *names: str) -> None:
    if any(not name.strip() for name in names):
        raise ValueError("字段名不能为空")
    if any(not set(names).issubset(row) for row in rows):
        raise ValueError("输入表缺少指定字段")


def _time(text: str) -> datetime | None:
    try:
        value = datetime.fromisoformat(text.strip())
        if value.tzinfo is not None:
            value = value.astimezone(timezone.utc).replace(tzinfo=None)
        return value
    except (ValueError, OverflowError):
        return None


def _hours(text: str) -> float | None:
    try:
        value = float(text)
    except ValueError:
        return None
    return value if isfinite(value) else None


def _unique_keys(rows: list[dict[str, str]], key: str) -> Counter:
    return Counter(row[key].strip() for row in rows if row[key].strip())


def audit_icu_admission_links(admission_rows: list[dict[str, str]],
                              stay_rows: list[dict[str, str]],
                              chart_rows: list[dict[str, str]]) -> dict:
    """核查 MIMIC 住院归属并运行原作 icustay_times SQL。admission 需 subject_id/hadm_id，stay 另需 stay_id，chart 需 stay_id/itemid/charttime。仅汇总心率观测覆盖，时点不代表真实入出 ICU 时刻。"""
    _columns(admission_rows, "hadm_id", "subject_id")
    _columns(stay_rows, "stay_id", "subject_id", "hadm_id")
    _columns(chart_rows, "stay_id", "itemid", "charttime")
    admissions = _unique_keys(admission_rows, "hadm_id")
    stays = _unique_keys(stay_rows, "stay_id")
    owners = {r["hadm_id"].strip(): r["subject_id"].strip() for r in admission_rows
              if admissions[r["hadm_id"].strip()] == 1}
    different_subject = 0
    missing_admission = 0
    incomplete = 0
    ambiguous = 0
    valid_stays = {}
    for row in stay_rows:
        stay, admission, subject = (row[k].strip() for k in ("stay_id", "hadm_id", "subject_id"))
        if not all((stay, admission, subject)):
            incomplete += 1
        elif stays[stay] != 1 or admissions[admission] > 1:
            ambiguous += 1
        elif admission not in owners:
            missing_admission += 1
        elif not owners[admission]:
            incomplete += 1
        elif owners[admission] != subject:
            different_subject += 1
        else:
            valid_stays[stay] = (stay, admission, subject)

    events = []
    invalid_heart_times = 0
    unlinked_chart_rows = 0
    for row in chart_rows:
        stay, item = row["stay_id"].strip(), row["itemid"].strip()
        if stay not in valid_stays:
            unlinked_chart_rows += 1
            continue
        when = _time(row["charttime"])
        if when is None:
            invalid_heart_times += item == "220045"
            continue
        events.append((stay, item, when.isoformat()))
    with closing(sqlite3.connect(":memory:")) as db:
        db.executescript("""
            ATTACH ':memory:' AS mimiciv_icu;
            ATTACH ':memory:' AS mimiciv_derived;
            CREATE TABLE mimiciv_icu.icustays(stay_id TEXT, hadm_id TEXT, subject_id TEXT);
            CREATE TABLE mimiciv_icu.chartevents(stay_id TEXT, itemid TEXT, charttime TEXT);
        """)
        db.executemany("INSERT INTO mimiciv_icu.icustays VALUES (?,?,?)", valid_stays.values())
        db.executemany("INSERT INTO mimiciv_icu.chartevents VALUES (?,?,?)", events)
        db.executescript((_VENDOR / "icustay_times.sql").read_text(encoding="utf-8"))
        n_stays, n_with_hr = db.execute(
            "SELECT count(*), count(intime_hr) FROM mimiciv_derived.icustay_times"
        ).fetchone()
    return {"stays_total": len(stay_rows), "linked_stays": n_stays,
            "stays_with_heart_rate": n_with_hr, "stays_without_heart_rate": n_stays - n_with_hr,
            "missing_admission": missing_admission, "subject_conflicts": different_subject,
            "incomplete_keys": incomplete, "ambiguous_keys": ambiguous,
            "unlinked_chart_rows": unlinked_chart_rows, "invalid_heart_rate_times": invalid_heart_times}


def bin_mimic_event_times(event_rows: list[dict[str, str]], time_col: str, anchor_year_col: str,
                          first_day: int, days_per_bin: int, number_of_bins: int) -> dict:
    """按 MIMIC-IV-Data-Pipeline 原作 get_range 将事件换成相对锚定年元旦的日偏移，再统计左闭右开的等宽日箱。时区换算至 UTC；仅支持 1678–2261 年，绝对偏移超过十万天计无效。"""
    import pandas as pd
    from .literature_vendor.mimic_anchor_range import get_range

    _columns(event_rows, time_col, anchor_year_col)
    if days_per_bin < 1 or not 1 <= number_of_bins <= _MAX_BINS:
        raise ValueError("箱宽须为正天数，箱数须在 1 至 256 之间")
    valid_times, years = [], []
    for row in event_rows:
        time = _time(row[time_col])
        try:
            year = int(row[anchor_year_col])
            origin = datetime(year, 1, 1)
        except (ValueError, OverflowError):
            continue
        # pandas Timedelta[ns] holds ca. 106751 days. Keep extreme mismatched
        # anchor years separate so a malformed row cannot overflow a batch.
        if (time is not None and 1678 <= time.year <= 2261 and 1678 <= year <= 2261
                and abs((time - origin).days) <= 100_000):
            valid_times.append(time)
            years.append(year)

    counts = [0] * number_of_bins
    outside = 0
    if valid_times:
        frame = pd.DataFrame({"time": pd.Series(valid_times, dtype="datetime64[us]"), "anchor": years})
        for day in get_range(frame, "time", "anchor", measure="days"):
            index = (int(day) - first_day) // days_per_bin
            if 0 <= index < number_of_bins:
                counts[index] += 1
            else:
                outside += 1
    return {"total_rows": len(event_rows), "invalid_rows": len(event_rows) - len(valid_times),
            "out_of_range": outside, "bin_counts": counts, "first_day": first_day,
            "days_per_bin": days_per_bin}


def profile_hourly_coverage(stay_rows: list[dict[str, str]], event_rows: list[dict[str, str]],
                            stay_col: str, start_col: str, time_col: str,
                            value_col: str, window_hours: int) -> dict:
    """参照 MIMIC-Extract 按入住起点检查小时窗观测。每次入住一行，事件为同一指标，非空值含零；汇总小时箱 [h,h+1) 内的观测及缺失，不插补。"""
    _columns(stay_rows, stay_col, start_col)
    _columns(event_rows, stay_col, time_col, value_col)
    if not 1 <= window_hours <= _MAX_BINS:
        raise ValueError("观察时长须在 1 至 256 小时之间")
    keys = _unique_keys(stay_rows, stay_col)
    starts = {}
    for row in stay_rows:
        key = row[stay_col].strip()
        when = _time(row[start_col])
        if keys[key] == 1 and when is not None:
            starts[key] = when
    occupied = set()
    events = [0] * window_hours
    covered = [0] * window_hours
    skipped = Counter()
    for row in event_rows:
        key = row[stay_col].strip()
        when = _time(row[time_col])
        if key not in starts:
            skipped["unlinked_events"] += 1
        elif when is None:
            skipped["invalid_times"] += 1
        else:
            hour = int((when - starts[key]).total_seconds() // 3600)
            if not 0 <= hour < window_hours:
                skipped["outside_window"] += 1
            elif not row[value_col].strip():
                skipped["missing_values"] += 1
            else:
                events[hour] += 1
                if (key, hour) not in occupied:
                    covered[hour] += 1
                    occupied.add((key, hour))
    expected = len(starts) * window_hours
    return {"eligible_stays": len(starts), "invalid_stay_rows": len(stay_rows) - len(starts),
            "expected_stay_hours": expected, "observed_stay_hours": len(occupied),
            "missing_stay_hours": expected - len(occupied), "events_per_hour": events,
            "stays_observed_per_hour": covered,
            **{k: skipped[k] for k in ("unlinked_events", "outside_window", "invalid_times", "missing_values")}}


def audit_prediction_availability(window_rows: list[dict[str, str]], event_rows: list[dict[str, str]],
                                  stay_col: str, start_col: str, end_col: str, event_col: str,
                                  available_col: str, cutoff_hour: int, include_end: bool = True) -> dict:
    """调用 YAIB-cohorts 的 stop_window_at 裁剪入住观察窗。所有时点用同一相对小时坐标；分别检查事件时间与记录可用时间，仅汇总，include_end 决定截止点是否可用。"""
    import pandas as pd
    from .literature_vendor.yaib_window import stop_window_at

    _columns(window_rows, stay_col, start_col, end_col)
    _columns(event_rows, stay_col, event_col, available_col)
    keys = _unique_keys(window_rows, stay_col)
    spans = []
    for row in window_rows:
        key = row[stay_col].strip()
        start, end = _hours(row[start_col]), _hours(row[end_col])
        if keys[key] == 1 and start is not None and end is not None and start <= end and start <= cutoff_hour:
            spans.append((key, start, end))
    frame = pd.DataFrame(spans, columns=["stay_id", "start", "end"])
    limits = stop_window_at(frame, cutoff_hour)
    bounds = {key: (start, end) for key, start, end in limits.itertuples(index=False, name=None)}
    counts = Counter()
    for row in event_rows:
        key = row[stay_col].strip()
        event, available = _hours(row[event_col]), _hours(row[available_col])
        if key not in bounds:
            counts["unlinked_events"] += 1
        elif event is None or available is None or available < event:
            counts["invalid_times"] += 1
        else:
            start, end = bounds[key]
            if event < start or event > end or (event == end and not include_end):
                counts["event_outside"] += 1
            elif available > end or (available == end and not include_end):
                counts["unavailable_at_cutoff"] += 1
            else:
                counts["available_events"] += 1
    return {"total_events": len(event_rows), "eligible_stays": len(spans),
            "invalid_window_rows": len(window_rows) - len(spans),
            **{k: counts[k] for k in ("available_events", "event_outside", "unavailable_at_cutoff",
                                      "unlinked_events", "invalid_times")}}


def check_omop_foreign_key(event_rows: list[dict[str, str]], parent_rows: list[dict[str, str]],
                           event_key: str, parent_key: str) -> dict:
    """参照 OHDSI DQD 的外键核查。对两份给定投影核对非空外键，不作全库结论；计数区分缺失、孤儿和父键歧义，定位最多八条数据记录（首条为 1）。"""
    _columns(event_rows, event_key)
    _columns(parent_rows, parent_key)
    parents = _unique_keys(parent_rows, parent_key)
    null_count = 0
    ambiguous_count = 0
    orphan_count = 0
    examples = []
    for index, row in enumerate(event_rows, 1):
        value = row[event_key].strip()
        if not value:
            null_count += 1
        elif not parents[value]:
            orphan_count += 1
            if len(examples) < _MAX_EXAMPLES:
                examples.append(index)
        elif parents[value] > 1:
            ambiguous_count += 1
    return {"rule": "foreign_key_exists", "total_rows": len(event_rows),
            "checked_nonnull": len(event_rows) - null_count, "null_keys": null_count,
            "orphan_rows": orphan_count, "ambiguous_parent_rows": ambiguous_count,
            "matched_unique": len(event_rows) - null_count - orphan_count - ambiguous_count,
            "orphan_record_numbers": examples}


def profile_omop_groups(person_rows: list[dict[str, str]], person_key: str, group_col: str,
                        groups: list[str], minimum_cell_count: int) -> dict:
    """参照 OHDSI Achilles 的人群分布，按给定类别顺序汇总去重人数。小计小于阈值用 null；冲突或缺失归属单列，输出不含标识、分组值或逐人明细。"""
    _columns(person_rows, person_key, group_col)
    if not 1 <= len(groups) <= _MAX_BINS or any(not group.strip() for group in groups):
        raise ValueError("请传入 1 至 256 个非空分组值")
    names = [g.strip() for g in groups]
    if len(set(names)) != len(names) or minimum_cell_count < 1:
        raise ValueError("分组值须唯一，小组计数阈值至少为 1")
    assigned = {}
    conflicts = set()
    missing_person_rows = 0
    for row in person_rows:
        key, group = row[person_key].strip(), row[group_col].strip()
        if not key:
            missing_person_rows += 1
        elif group:
            if key in assigned and assigned[key] not in ("", group):
                conflicts.add(key)
            assigned[key] = group
        else:
            assigned.setdefault(key, "")
    frequencies = Counter(group for key, group in assigned.items() if key not in conflicts)
    def suppress(count: int) -> int | None:
        return count if count >= minimum_cell_count else None
    return {"counts_by_requested_group": [suppress(frequencies[g]) for g in names],
            "minimum_cell_count": minimum_cell_count, "conflicting_people": suppress(len(conflicts)),
            "unknown_group_people": suppress(frequencies[""]), "missing_person_rows": suppress(missing_person_rows)}


TOOLS = (
    (audit_icu_admission_links, "MIMIC Code Repository", "原作组件"),
    (bin_mimic_event_times, "MIMIC-IV-Data-Pipeline", "原作组件"),
    (profile_hourly_coverage, "MIMIC-Extract", "项目自实现"),
    (audit_prediction_availability, "YAIB", "原作组件"),
    (check_omop_foreign_key, "OHDSI DataQualityDashboard", "项目自实现"),
    (profile_omop_groups, "OHDSI Achilles", "项目自实现"),
)
