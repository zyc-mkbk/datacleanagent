"""Synthetic examples shared by the individual tools and the runtime acceptance runner."""

from copy import deepcopy
import json

import pytest

from lib import literature_matching as tools


def lab(name, code, unit="mg/dL", scope="demo"):
    return {"name": name, "code": code, "unit": unit, "scope": scope}


CASES = {
    "find_lab_alias_candidates": dict(
        source_rows=[lab("总胆红素", "T"), lab("直接胆红素", "D"), lab("罕见 R", "R"), lab("胆红素", "")],
        reference_rows=[lab("胆红素（总量）", "T"), lab("直接胆红素", "D"), lab("罕见 R", "R")],
        name_column="name", code_column="code", unit_column="unit", scope_column="scope",
    ),
    "block_record_pairs": dict(
        left_rows=[{"code": "X"}, {"code": ""}, {"code": "Z"}],
        right_rows=[{"code": "X"}, {"code": "X"}, {"code": ""}],
        key_columns=["code"],
    ),
    "find_labeled_cell_errors": dict(
        data_rows=[{"value": s} for s in ["AB!", "CD!", "EF!", "rare", "okay", "untested"]],
        label_rows=[{"word": s, "label": c} for s, c in
                    [("AB!", "error"), ("CD!", "error"), ("rare", "clean"), ("okay", "clean")]],
        value_column="value", label_value_column="word", label_class_column="label",
    ),
    "suggest_corrections_from_pairs": dict(
        data_rows=[{"v": v} for v in ["Typo-A", "Typo-B", "unseen"]],
        example_rows=[{"dirty": v, "clean": c} for v,c in
                      [("Typo-A", "A"), ("Typo-A", "A"), ("Typo-B", "B1"), ("Typo-B", "B2")]],
        value_column="v", observed_column="dirty", target_column="clean",
    ),
    "rank_values_by_context": dict(
        data_rows=[{"ctx": k, "v": v} for k,v in [("K", "typo"), ("K", "unusual"), ("P", "x"), ("Z", "x")]],
        example_rows=[{"ctx": k, "v": v} for k,v in
                      [("K", "normal"), ("K", "normal"), ("K", "unusual"), ("P", "A"), ("P", "B")]],
        context_columns=["ctx"], value_column="v",
    ),
    "rank_unlabeled_pairs": dict(
        left_rows=[{"name": "rare A", "unit": "u"}, {"name": "ghost", "unit": ""}],
        right_rows=[{"name": "rare A", "unit": "u"}, {"name": "other", "unit": "u"}],
        fields=["name", "unit"],
    ),
    "check_dictionary_relations": dict(
        data_rows=[{"code": code, "unit": unit} for code,unit in [("A","u"), ("A","v"), ("B","v")]],
        knowledge_rows=[{"code": "A", "unit": "u"}], key_columns=["code"], value_column="unit",
        complete_for_listed_keys=True,
    ),
}


def test_lab_alias_evidence_and_missing_scope():
    result = tools.find_lab_alias_candidates(**CASES["find_lab_alias_candidates"])
    pairs = {(item["source_row"], item["reference_row"]): item for item in result["examples"]}
    assert "scoped_code" in pairs[1, 1]["blocking_rules"]
    assert pairs[1, 1]["conflict_fields"] == []
    assert pairs[1, 2]["conflict_fields"] == ["code"]
    assert "scoped_code" in pairs[3, 3]["blocking_rules"]
    assert "code" in pairs[4, 1]["unknown_fields"]
    case = {**CASES["find_lab_alias_candidates"], "source_rows": [lab("总胆红素", "T", scope="another")]}
    pair = tools.find_lab_alias_candidates(**case)["examples"][0]
    assert "scoped_code" not in pair["blocking_rules"]
    assert pair["conflict_fields"] == ["scope"] and pair["unknown_fields"] == ["code"]


def test_dedupe_word_and_fingerprint_originate_from_upstream(monkeypatch):
    calls = []
    for name in ("tokenFieldPredicate", "fingerprint"):
        original = getattr(tools.dedupe_predicates, name)

        def traced(value, func=original, label=name):
            calls.append(label)
            return func(value)

        monkeypatch.setattr(tools.dedupe_predicates, name, traced)
    match = tools.find_lab_alias_candidates(
        [lab("Total Bili", "")], [lab("Bili Total", "")], "name", "code", "unit", "scope")
    assert set(calls) == {"tokenFieldPredicate", "fingerprint"}
    assert match["examples"][0]["blocking_rules"] == ["dedupe.fingerprint", "dedupe.tokenFieldPredicate"]
    assert match["counts"]["incomplete"] == 1


def test_exact_blocks_count_without_materializing_cartesian_product():
    result = tools.block_record_pairs(**CASES["block_record_pairs"])
    assert result["counts"]["candidate_pairs"] == 2
    assert result["examples"] == [{"left_row": 1, "right_row": 1}, {"left_row": 1, "right_row": 2}]
    rows = [{"k": "same"}] * 500
    result = tools.block_record_pairs(rows, rows, ["k"])
    assert result["counts"]["candidate_pairs"] == 250000
    assert len(result["examples"]) == 24


def test_labeled_patterns_report_review_and_protect_normal():
    result = tools.find_labeled_cell_errors(**CASES["find_labeled_cell_errors"])
    assert result["counts"] == {"known_error": 2, "review_error_only_shape": 1, "known_clean": 2, "unassessed": 1}
    bad = deepcopy(CASES["find_labeled_cell_errors"])
    bad["label_rows"].append({"word": "AB!", "label": "clean"})
    counts = tools.find_labeled_cell_errors(**bad)["counts"]
    assert counts["conflicting_labels"] == 1 and "review_error_only_shape" not in counts


def test_correction_lookup_rejects_ambiguous_examples():
    result = tools.suggest_corrections_from_pairs(**CASES["suggest_corrections_from_pairs"])
    assert result["counts"] == {"single_candidate": 1, "ambiguous": 1, "unseen": 1}
    assert result["examples"][0]["example_rows"] == [1]
    assert result["examples"][1]["example_rows"] == [3, 4]


def test_context_frequencies_rank_candidates_and_preserve_rare():
    result = tools.rank_values_by_context(**CASES["rank_values_by_context"])
    assert result["counts"] == {"ranked_candidates": 1, "observed_in_reference": 1, "tied_candidates": 1, "unknown_context": 1}
    assert result["examples"][0]["candidates"] == [{"example_row": 1, "support_count": 2},
                                                   {"example_row": 3, "support_count": 1}]


def test_unlabeled_ranking_and_product_limit():
    result = tools.rank_unlabeled_pairs(**CASES["rank_unlabeled_pairs"])
    assert result["counts"]["candidate_pairs"] == 2
    best, second = result["examples"]
    assert best["right_row"] == 1 and best["agreement_score"] > second["agreement_score"]
    assert second["conflict_fields"] == ["name"]
    rows = [{"k": "common"}] * 400
    with pytest.raises(ValueError, match="上限"):
        tools.rank_unlabeled_pairs(rows, rows, ["k"])


def test_knowledge_distinguishes_open_world_and_closed_coverage():
    case = CASES["check_dictionary_relations"]
    assert tools.check_dictionary_relations(**case)["counts"] == {"supported": 1, "conflict": 1, "unknown": 1}
    open_world = {**case, "complete_for_listed_keys": False}
    assert tools.check_dictionary_relations(**open_world)["counts"] == {"supported": 1, "unlisted": 1, "unknown": 1}


@pytest.mark.parametrize("fn,source,origin", tools.TOOLS)
def test_no_writes_or_record_values_in_output(fn, source, origin):
    original = deepcopy(CASES[fn.__name__])
    assert origin == ("原作组件" if source == "Dedupe" else "项目自实现")
    result = fn(**CASES[fn.__name__])
    assert original == CASES[fn.__name__]
    out = json.dumps(result, ensure_ascii=False)
    for value in ("总胆红素", "Typo-A", "rare A", "unusual", "AB!"):
        assert value not in out


def test_missing_column_is_rejected():
    with pytest.raises(ValueError, match="表头"):
        tools.block_record_pairs([{"wrong": "a"}], [{"code":"a"}], ["code"])
