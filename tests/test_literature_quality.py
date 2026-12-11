"""本地合成样例。CASES 也供 AgentScope 层的 CSV 端到端验收使用。"""

import copy
import json

import pytest

from lib import literature_quality as quality


CASES = {
    "ehr_observation_mask": (
        {"data_rows": [{"obs": v} for v in ["0", "7", "", "3"]], "column": "obs"},
        {"rows": 4, "observed": 3, "missing": 1, "missing_row_numbers": [3]},
    ),
    "audit_coded_field": (
        {"data_rows": [{"code": v} for v in ["0", "", "NA", "X"]], "column": "code",
         "missing_codes": ["NA"], "allowed_values": ["0", "1"]},
        {"rows": 4, "nonmissing": 2, "coded_missing": 1, "blank_missing": 1,
         "outside_domain": 1, "outside_row_numbers": [4]},
    ),
    "check_functional_dependency": (
        {"data_rows": [
            {"site": "S", "code": "A", "unit": "mg"},
            {"site": "S", "code": "A", "unit": "mL"},
            {"site": "T", "code": "A", "unit": "kg"},
            {"site": "S", "code": "A", "unit": ""},
        ], "key_columns": ["site", "code"], "value_column": "unit"},
        {"rows": 4, "skipped_incomplete": 1, "conflict_keys": 1,
         "conflict_rows": 2, "conflict_row_numbers": [1, 2]},
    ),
    "profile_source_completeness": (
        {"data_rows": [
            {"site": g, "obs": v}
            for g, vs in [("source_A", ["0", "2", "", "4"]), ("source_B", ["1", "", "", "2"])]
            for v in vs
        ], "source_column": "site", "value_column": "obs"},
        {"group_count": 2, "missing_source": 0,
         "groups": [{"source_first_row": 1, "rows": 4, "nonmissing": 3},
                    {"source_first_row": 5, "rows": 4, "nonmissing": 2}]},
    ),
    "compare_linked_values": (
        {"left_rows": [
            {"code": k, "unit": u} for k, u in
            [("A","u1"), ("B","u1"), ("C","u3"), ("D","u1"), ("","u1"), ("E","u1")]
        ], "right_rows": [
            {"item": k, "canonical_unit": u} for k, u in
            [("A","u1"), ("B","u2"), ("C","u3"), ("C","u4"), ("E","")]
        ], "left_keys": ["code"], "right_keys": ["item"],
         "left_value": "unit", "right_value": "canonical_unit"},
        {"left_rows": 6, "conflicting": 1, "matched_equal": 1, "no_link": 1,
         "ambiguous_reference": 1, "insufficient_value": 1, "missing_key": 1,
         "conflict_row_numbers": [2]},
    ),
    "validate_candidate_rule": (
        {"data_rows": [{"value": v} for v in ["0", "10", "11", "nan", ""]],
         "column": "value", "rule": {"kind": "numeric_range", "min": "0", "max": "10"}},
        {"kind": "numeric_range", "evaluated": 4, "skipped_blank": 1, "violations": 2,
         "nonnumeric": 1, "violation_row_numbers": [3, 4]},
    ),
}


@pytest.mark.parametrize("name", CASES)
def test_synthetic_quality_cases(name):
    inputs, expected = CASES[name]
    original = copy.deepcopy(inputs)
    result = getattr(quality, name)(**inputs)
    json.dumps(result, allow_nan=False)
    assert inputs == original
    for key, value in expected.items():
        assert result[key] == value


def test_declarations_are_complete():
    assert set(CASES) == {fn.__name__ for fn, _, _ in quality.TOOLS}


def test_report_limits_and_absent_source():
    values = [{"site": f"private-{i}", "v": ""} for i in range(70)]
    values.append({"site": " ", "v": "0"})
    groups = quality.profile_source_completeness(values, "site", "v")
    assert groups["group_count"] == 70 and groups["omitted_groups"] == 38
    assert groups["missing_source"] == 1 and len(groups["groups"]) == 32
    assert "private" not in json.dumps(groups)
    mask = quality.ehr_observation_mask(values, "v")
    assert mask["missing"] == 70 and len(mask["missing_row_numbers"]) == 20


@pytest.mark.parametrize("rule", [
    {"kind": "anything"}, {"kind": "required", "expr": "arbitrary text"},
    {"kind": "numeric_range", "min": "nan", "max": "1"},
    {"kind": "numeric_range", "min": "5", "max": "4"},
    {"kind": "one_of", "values": []}, {"kind": "one_of", "values": [None]},
])
def test_rejects_unexecutable_candidate_rules(rule):
    with pytest.raises(ValueError):
        quality.validate_candidate_rule([{"v": "x"}], "v", rule)


def test_required_and_domain_have_different_blank_policy():
    rows = [{"v": "A"}, {"v": " "}, {"v": "unknown"}]
    required = quality.validate_candidate_rule(rows, "v", {"kind": "required"})
    domain = quality.validate_candidate_rule(rows, "v", {"kind": "one_of", "values": ["A"]})
    assert required["violation_row_numbers"] == [2]
    assert domain["skipped_blank"] == 1 and domain["violation_row_numbers"] == [3]


def test_invalid_columns_and_metadata():
    with pytest.raises(ValueError):
        quality.check_functional_dependency([{"key": "one"}], ["key"], "missing")
    with pytest.raises(ValueError):
        quality.audit_coded_field([], "v", ["0"], ["0"])
    with pytest.raises(ValueError):
        quality.compare_linked_values([], [], ["a"], ["b", "c"], "v", "v")
