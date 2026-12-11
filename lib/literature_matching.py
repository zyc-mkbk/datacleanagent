"""无模型的只读实体匹配与修复证据。记录位置为 CSV 表头之后从 1 起算的数据行号。"""

from collections import Counter, defaultdict
from heapq import nlargest
from itertools import islice
from math import log1p
import re
import unicodedata

from .literature_vendor import dedupe_predicates


Table = list[dict[str, str]]
_SAMPLE = 24
# Common blocking keys can generate a Cartesian product even for small CSVs.
_MAX_PAIR_VISITS = 100_000


def _columns(columns: list[str]) -> None:
    if not isinstance(columns, list) or not columns or not all(isinstance(c, str) and c for c in columns):
        raise ValueError("请指定非空的字段列表。")
    if len(set(columns)) != len(columns):
        raise ValueError("请指定非空、互不重复的字段。")


def _require(rows: Table, columns: list[str]) -> None:
    _columns(columns)
    if rows and not all(c in rows[0] for c in columns):
        raise ValueError("指定的字段不在表头中。")


def _key(row: dict[str, str], columns: list[str]) -> tuple[str, ...]:
    values = tuple(row[c].strip() for c in columns)
    return values if all(values) else ()


def _result(counts: Counter, findings: list[dict]) -> dict:
    return {"counts": dict(counts), "examples": findings, "example_limit": _SAMPLE,
            "row_numbering": "1-based data records, excluding the header"}


def _check_volume(visits: int) -> None:
    if visits > _MAX_PAIR_VISITS:
        raise ValueError("候选比较超过上限，请按一个有业务意义的字段缩小输入范围。")


def _lab_keys(row: dict[str, str], name: str, code: str, scope: str):
    namespace, identifier = row[scope].strip(), row[code].strip()
    if namespace and identifier:
        yield ("scoped_code", namespace, identifier)
    label = unicodedata.normalize("NFKC", row[name]).casefold().strip()
    if label:
        for token in sorted(dedupe_predicates.tokenFieldPredicate(label)):
            yield ("dedupe.tokenFieldPredicate", token)
        for fingerprint in dedupe_predicates.fingerprint(label):
            yield ("dedupe.fingerprint", fingerprint)
    # Adjacent CJK ideographs let related unsegmented Chinese labels share a block.
    for gram in sorted(set(re.findall(r"(?=([\u3400-\u9fff]{2}))", row[name].strip()))):
        yield ("name_bigram", gram)


def find_lab_alias_candidates(source_rows: Table, reference_rows: Table, name_column: str,
                              code_column: str, unit_column: str, scope_column: str) -> dict:
    """用 Dedupe 原作分词与词序指纹召回候选；项目另查规范编码、单位与冲突，不执行训练或合并。"""
    columns = [name_column, code_column, unit_column, scope_column]
    for rows in (source_rows, reference_rows):
        _require(rows, columns)
    index = defaultdict(list)
    for pos, row in enumerate(reference_rows, 1):
        for key in _lab_keys(row, name_column, code_column, scope_column):
            index[key].append(pos)
    counts, examples, visits = Counter(), [], 0
    for i, row in enumerate(source_rows, 1):
        candidates = defaultdict(set)
        for key in _lab_keys(row, name_column, code_column, scope_column):
            positions = index.get(key, ())
            visits += len(positions)
            _check_volume(visits)
            for j in positions:
                candidates[j].add(key[0])
        counts["source_with_candidates" if candidates else "source_without_candidates"] += 1
        for j in sorted(candidates):
            ref = reference_rows[j - 1]
            support, conflict, unknown = [], [], []
            same_scope = bool(row[scope_column].strip()) and row[scope_column].strip() == ref[scope_column].strip()
            for field in (scope_column, code_column, unit_column):
                a, b = row[field].strip(), ref[field].strip()
                if not a or not b or (field == code_column and not same_scope):
                    unknown.append(field)
                elif a == b:
                    support.append(field)
                else:
                    conflict.append(field)
            counts["candidate_pairs"] += 1
            counts["conflict" if conflict else "incomplete" if unknown else "consistent_code_and_unit"] += 1
            if len(examples) < _SAMPLE:
                examples.append({"source_row": i, "reference_row": j, "blocking_rules": sorted(candidates[j]),
                                 "support_fields": support, "conflict_fields": conflict, "unknown_fields": unknown})
    return _result(counts, examples)


def block_record_pairs(left_rows: Table, right_rows: Table, key_columns: list[str]) -> dict:
    """Magellan 启发的项目精确分块。只召回指定字段全部非空且相等的跨表候选，不判定实体等价。"""
    for rows in (left_rows, right_rows):
        _require(rows, key_columns)
    groups = defaultdict(list)
    for j, row in enumerate(right_rows, 1):
        if key := _key(row, key_columns):
            groups[key].append(j)
    counts, examples = Counter(), []
    for i, row in enumerate(left_rows, 1):
        group = groups.get(_key(row, key_columns), ())
        counts["candidate_pairs"] += len(group)
        counts["left_with_candidates" if group else "left_without_candidates"] += 1
        for j in group[:_SAMPLE - len(examples)]:
            examples.append({"left_row": i, "right_row": j})
    return {**_result(counts, examples), "exact_fields": key_columns}


def _shape(value: str) -> tuple[str, ...]:
    # Keep punctuation literal; 'A-12' and 'A/12' denote different formats.
    return tuple("L" if c.isalpha() else "D" if c.isdigit() else c for c in value)


def find_labeled_cell_errors(data_rows: Table, label_rows: Table, value_column: str,
                             label_value_column: str, label_class_column: str) -> dict:
    """Raha 启发的项目检测。标签仅取 clean/error；已标错误和仅在错误样例出现的形状分别计数。"""
    _require(data_rows, [value_column])
    _require(label_rows, [label_value_column, label_class_column])
    labels, shape_values = defaultdict(set), defaultdict(lambda: defaultdict(set))
    for row in label_rows:
        value, label = row[label_value_column].strip(), row[label_class_column].strip()
        if label not in {"clean", "error"}:
            raise ValueError("训练标签只能为 clean 或 error。")
        if value:
            labels[value].add(label)
            shape_values[_shape(value)][label].add(value)
    counts, examples = Counter(), []
    for i, row in enumerate(data_rows, 1):
        value = row[value_column].strip()
        known = labels.get(value, set())
        shape = shape_values.get(_shape(value), {})
        if not value:
            status = "empty_unassessed"
        elif len(known) > 1:
            status = "conflicting_labels"
        elif known:
            status = "known_" + next(iter(known))
        elif not shape.get("clean") and len(shape.get("error", ())) >= 2:
            status = "review_error_only_shape"
        else:
            status = "unassessed"
        counts[status] += 1
        if status in {"known_error", "review_error_only_shape", "conflicting_labels"} and len(examples) < _SAMPLE:
            examples.append({"row": i, "field": value_column, "status": status})
    return _result(counts, examples)


def suggest_corrections_from_pairs(data_rows: Table, example_rows: Table, value_column: str,
                                   observed_column: str, target_column: str) -> dict:
    """Baran 启发的项目候选建议。按已授权纠正样例查找精确映射；用样例行指向候选，歧义不选。"""
    _require(data_rows, [value_column])
    _require(example_rows, [observed_column, target_column])
    mappings = defaultdict(dict)
    for j, row in enumerate(example_rows, 1):
        source, target = row[observed_column], row[target_column]
        if source.strip() and target.strip():
            mappings[source].setdefault(target, j)
    counts, examples = Counter(), []
    for i, row in enumerate(data_rows, 1):
        value = row[value_column]
        targets = mappings.get(value, {})
        if not targets:
            status = "unseen"
        elif len(targets) > 1:
            status = "ambiguous"
        elif value in targets:
            status = "unchanged"
        else:
            status = "single_candidate"
        counts[status] += 1
        if status in {"single_candidate", "ambiguous"} and len(examples) < _SAMPLE:
            examples.append({"row": i, "status": status, "distinct_candidates": len(targets),
                             "example_rows": list(islice(targets.values(), 3))})
    return {**_result(counts, examples), "candidate_value_column": target_column}


def rank_values_by_context(data_rows: Table, example_rows: Table, context_columns: list[str], value_column: str) -> dict:
    """HoloClean 启发的条件频率基线。只对参考上下文中未出现的取值报告候选，不运行概率修复模型。"""
    for rows in (data_rows, example_rows):
        _require(rows, [*context_columns, value_column])
    groups = defaultdict(Counter)
    positions = {}
    for j, row in enumerate(example_rows, 1):
        ctx, value = _key(row, context_columns), row[value_column]
        if ctx and value.strip():
            groups[ctx][value] += 1
            positions.setdefault((ctx, value), j)
    tops = {ctx: freq.most_common(3) for ctx, freq in groups.items()}
    counts, examples = Counter(), []
    for i, row in enumerate(data_rows, 1):
        ctx, value = _key(row, context_columns), row[value_column]
        if ctx not in groups:
            status = "unknown_context"
        elif value in groups[ctx]:
            status = "observed_in_reference"
        else:
            top = tops[ctx]
            status = "tied_candidates" if len(top) > 1 and top[0][1] == top[1][1] else "ranked_candidates"
            if len(examples) < _SAMPLE:
                examples.append({"row": i, "status": status, "domain_size": len(groups[ctx]),
                                 "candidates": [{"example_row": positions[ctx, target], "support_count": count}
                                                for target, count in top]})
        counts[status] += 1
    return _result(counts, examples)


def rank_unlabeled_pairs(left_rows: Table, right_rows: Table, fields: list[str]) -> dict:
    """ZeroER 启发的无标签匹配基线。按字段非空精确一致及参考频率排序候选，不拟合 ZeroER 模型。"""
    for rows in (left_rows, right_rows):
        _require(rows, fields)
    index = defaultdict(list)
    for j, row in enumerate(right_rows, 1):
        for field in fields:
            if value := row[field].strip():
                index[field, value].append(j)
    counts, best, visits = Counter(), [], 0
    for i, row in enumerate(left_rows, 1):
        scores = Counter()
        for field in fields:
            positions = index.get((field, row[field].strip()), ())
            visits += len(positions)
            _check_volume(visits)
            if positions:
                weight = log1p(len(right_rows) / len(positions))
                for j in positions:
                    scores[j] += weight
        counts["candidate_pairs"] += len(scores)
        counts["left_with_candidates" if scores else "left_without_candidates"] += 1
        # Keep only the top sample, independent of the number of accepted pairs.
        top_for_row = nlargest(_SAMPLE, ((score, -i, -j) for j, score in scores.items()))
        best = nlargest(_SAMPLE, best + top_for_row)
    examples = []
    for score, neg_i, neg_j in best:
        i, j = -neg_i, -neg_j
        a, b = left_rows[i - 1], right_rows[j - 1]
        shared = [k for k in fields if a[k].strip() and a[k].strip() == b[k].strip()]
        conflicting = [k for k in fields if a[k].strip() and b[k].strip() and a[k].strip() != b[k].strip()]
        examples.append({"left_row": i, "right_row": j, "agreement_score": round(score, 4),
                         "agree_fields": shared, "conflict_fields": conflicting})
    return _result(counts, examples)


def check_dictionary_relations(data_rows: Table, knowledge_rows: Table, key_columns: list[str],
                               value_column: str, complete_for_listed_keys: bool = False) -> dict:
    """KATARA 启发的知识表校验。仅在知识表对已列键完整时报告冲突；未知键或缺值始终保留。"""
    for rows in (data_rows, knowledge_rows):
        _require(rows, [*key_columns, value_column])
    if type(complete_for_listed_keys) is not bool:
        raise ValueError("知识库覆盖标记必须是布尔值。")
    facts = defaultdict(dict)
    for j, row in enumerate(knowledge_rows, 1):
        key, value = _key(row, key_columns), row[value_column].strip()
        if key and value:
            facts[key].setdefault(value, j)
    counts, examples = Counter(), []
    for i, row in enumerate(data_rows, 1):
        key, value = _key(row, key_columns), row[value_column].strip()
        allowed = facts.get(key, {})
        if not allowed or not value:
            status = "unknown"
        elif value in allowed:
            status = "supported"
        elif complete_for_listed_keys:
            status = "conflict"
        else:
            status = "unlisted"
        counts[status] += 1
        if len(examples) < _SAMPLE:
            examples.append({"row": i, "status": status, "knowledge_row": allowed.get(value),
                             "known_values_for_key": len(allowed)})
    return _result(counts, examples)


TOOLS = (
    (find_lab_alias_candidates, "Dedupe", "原作组件"),
    (block_record_pairs, "Magellan / py_entitymatching", "项目自实现"),
    (find_labeled_cell_errors, "Raha", "项目自实现"),
    (suggest_corrections_from_pairs, "Baran", "项目自实现"),
    (rank_values_by_context, "HoloClean", "项目自实现"),
    (rank_unlabeled_pairs, "ZeroER", "项目自实现"),
    (check_dictionary_relations, "KATARA", "项目自实现"),
)
