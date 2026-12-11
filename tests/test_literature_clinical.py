"""Synthetic, public fixtures also used by the real AgentScope tool-call smoke test."""

import json

import pytest

from lib import literature_clinical as clinical


CASES = {
    "audit_icu_admission_links": (
        {"admission_rows": [{"subject_id": "P-A", "hadm_id": "A"},
                            {"subject_id": "P-B", "hadm_id": "B"}],
         "stay_rows": [{"subject_id": "P-A", "hadm_id": "A", "stay_id": "S1"},
                       {"subject_id": "P-B", "hadm_id": "B", "stay_id": "S2"},
                       {"subject_id": "P-A", "hadm_id": "absent", "stay_id": "S3"}],
         "chart_rows": [{"stay_id": "S1", "itemid": "220045", "charttime": "2001-01-01T11:30"},
                        {"stay_id": "S1", "itemid": "220045", "charttime": "2001-01-01T11:31"},
                        {"stay_id": "S2", "itemid": "other", "charttime": "2001-01-01T11:32"}]},
        {"linked_stays": 2, "stays_with_heart_rate": 1,
         "stays_without_heart_rate": 1, "missing_admission": 1}),
    "bin_mimic_event_times": (
        {"event_rows": [{"time": "1999-12-31T23:59:59", "year": "2000"},
                        {"time": "2000-01-01T00:00:00", "year": "2000"},
                        {"time": "2000-01-01T00:00:01", "year": "2000"},
                        {"time": "garbled", "year": "2000"}],
         "time_col": "time", "anchor_year_col": "year", "first_day": -1,
         "days_per_bin": 1, "number_of_bins": 2},
        {"bin_counts": [1, 2], "invalid_rows": 1, "out_of_range": 0}),
    "profile_hourly_coverage": (
        {"stay_rows": [{"stay": "S1", "start": "2001-01-01T00:00"}],
         "event_rows": [{"stay": "S1", "time": "2001-01-01T00:00", "value": "0"},
                        {"stay": "S1", "time": "2001-01-01T01:11", "value": ""},
                        {"stay": "S1", "time": "2001-01-01T02:24", "value": "6"},
                        {"stay": "S1", "time": "2001-01-01T02:44", "value": "7"},
                        {"stay": "S1", "time": "2001-01-01T03:00", "value": "8"}],
         "stay_col": "stay", "start_col": "start", "time_col": "time",
         "value_col": "value", "window_hours": 3},
        {"events_per_hour": [1, 0, 2], "stays_observed_per_hour": [1, 0, 1],
         "missing_stay_hours": 1, "outside_window": 1, "missing_values": 1}),
    "audit_prediction_availability": (
        {"window_rows": [{"stay": "S1", "start": "0", "end": "9"}],
         "event_rows": [{"stay": "S1", "event": "2", "reported": "3"},
                        {"stay": "S1", "event": "1", "reported": "4.1"},
                        {"stay": "S1", "event": "4.1", "reported": "4.1"},
                        {"stay": "S1", "event": "4", "reported": "4"}],
         "stay_col": "stay", "start_col": "start", "end_col": "end", "event_col": "event",
         "available_col": "reported", "cutoff_hour": 4, "include_end": True},
        {"available_events": 2, "unavailable_at_cutoff": 1, "event_outside": 1}),
    "check_omop_foreign_key": (
        {"event_rows": [{"pid": "P1"}, {"pid": "P2"}, {"pid": "orphan"}],
         "parent_rows": [{"key": "P1"}, {"key": "P2"}], "event_key": "pid", "parent_key": "key"},
        {"total_rows": 3, "checked_nonnull": 3, "matched_unique": 2,
         "orphan_rows": 1, "orphan_record_numbers": [3]}),
    "profile_omop_groups": (
        {"person_rows": [{"pid": "p1", "group": "A"}, {"pid": "p1", "group": "A"},
                         {"pid": "p2", "group": "A"}, {"pid": "p3", "group": "B"},
                         {"pid": "p4", "group": "B"}, {"pid": "p5", "group": "B"},
                         {"pid": "p6", "group": "C"}], "person_key": "pid",
         "group_col": "group", "groups": ["A", "B", "C"], "minimum_cell_count": 2},
        {"counts_by_requested_group": [2, 3, None], "minimum_cell_count": 2}),
}


@pytest.mark.parametrize("name", list(CASES))
def test_synthetic_examples(name):
    params, expected = CASES[name]
    before = json.dumps(params, sort_keys=True)
    result = getattr(clinical, name)(**params)
    assert {key: result[key] for key in expected} == expected
    assert before == json.dumps(params, sort_keys=True)
    assert "P-A" not in json.dumps(result)


def test_admission_key_ambiguity_is_excluded_from_derived_table():
    params, _ = CASES["audit_icu_admission_links"]
    ambiguous = {**params, "admission_rows": params["admission_rows"] + [params["admission_rows"][0]],
                 "stay_rows": params["stay_rows"] + [{"subject_id": "X", "hadm_id": "B", "stay_id": "S4"},
                                                     {"subject_id": "X", "hadm_id": "", "stay_id": ""}]}
    result = clinical.audit_icu_admission_links(**ambiguous)
    assert (result["linked_stays"], result["ambiguous_keys"], result["subject_conflicts"],
            result["incomplete_keys"], result["unlinked_chart_rows"]) == (1, 1, 1, 1, 2)


def test_prediction_window_boundary_and_delayed_availability():
    params, _ = CASES["audit_prediction_availability"]
    result = clinical.audit_prediction_availability(**{**params, "include_end": False})
    assert (result["available_events"], result["unavailable_at_cutoff"], result["event_outside"]) == (1, 1, 2)
    empty = clinical.audit_prediction_availability(**{**params, "window_rows": []})
    assert empty["eligible_stays"] == 0 and empty["unlinked_events"] == 4


def test_fk_samples_bounded_and_empty_keys_not_matched():
    result = clinical.check_omop_foreign_key(
        [{"v": "missing"}] * 20 + [{"v": " "}, {"v": "d"}],
        [{"v": ""}, {"v": "d"}, {"v": "d"}], "v", "v")
    assert (result["null_keys"], result["ambiguous_parent_rows"], result["orphan_rows"]) == (1, 1, 20)
    assert result["orphan_record_numbers"] == list(range(1, 9))


def test_group_counts_conflicting_people_and_threshold():
    result = clinical.profile_omop_groups(
        [{"i": "1", "g": "A"}, {"i": "1", "g": "B"}, {"i": "2", "g": "B"}],
        "i", "g", ["A", "B"], 1)
    assert result["conflicting_people"] == 1
    assert result["counts_by_requested_group"] == [None, 1]


def test_missing_header_does_not_silently_become_missing_data():
    with pytest.raises(ValueError, match="字段"):
        clinical.check_omop_foreign_key([{"unrelated": "1"}], [], "pid", "pid")


def test_incompatible_anchor_dates_are_counted_without_aborting_valid_rows():
    params, _ = CASES["bin_mimic_event_times"]
    changed = {**params, "event_rows": params["event_rows"] + [
        {"time": "3000-01-01", "year": "3000"}, {"time": "2220-01-01", "year": "1800"}]}
    result = clinical.bin_mimic_event_times(**changed)
    assert result["bin_counts"] == [1, 2]
    assert result["invalid_rows"] == 3
