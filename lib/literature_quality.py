"""本机只读质量检查。行号从 1 起，表示 CSV 中的数据记录序号。"""

from collections import defaultdict
from decimal import Decimal, InvalidOperation
from itertools import islice


_SAMPLE_LIMIT = 20
_GROUP_LIMIT = 32


def _columns(rows: list[dict[str, str]], names: list[str]) -> None:
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError("必须指定非空字段名")
    if any(any(name not in row for name in names) for row in rows):
        raise ValueError("所选字段不存在于输入表")


def _blank(value: str) -> bool:
    return not value.strip()


def _sample(sample: list[int], index: int) -> None:
    if len(sample) < _SAMPLE_LIMIT:
        sample.append(index)


def ehr_observation_mask(data_rows: list[dict[str, str]], column: str) -> dict:
    """ehrapy 思路的单字段观测掩码摘要。保留文本零，空白视为缺失，最多列出 20 个缺失记录位置。"""
    _columns(data_rows, [column])
    missing_rows: list[int] = []
    missing = 0
    for index, row in enumerate(data_rows, 1):
        if _blank(row[column]):
            missing += 1
            _sample(missing_rows, index)
    return {"rows": len(data_rows), "observed": len(data_rows) - missing,
            "missing": missing, "missing_row_numbers": missing_rows}


def audit_coded_field(data_rows: list[dict[str, str]], column: str, missing_codes: list[str],
                      allowed_values: list[str]) -> dict:
    """dataquieR 2 思路的元数据检查。给出约定缺失码和可选值域（空列表关闭值域检查），分别统计空白、哨兵和值域违例。"""
    _columns(data_rows, [column])
    sentinels, allowed = set(missing_codes), set(allowed_values)
    if any(_blank(v) for v in sentinels | allowed) or sentinels & allowed:
        raise ValueError("缺失码与合法值须为非空且互斥的文本值")
    blank = coded = outside = 0
    outside_rows: list[int] = []
    for index, row in enumerate(data_rows, 1):
        value = row[column]
        if _blank(value):
            blank += 1
        elif value in sentinels:
            coded += 1
        elif allowed and value not in allowed:
            outside += 1
            _sample(outside_rows, index)
    return {"rows": len(data_rows), "blank_missing": blank, "coded_missing": coded,
            "nonmissing": len(data_rows) - blank - coded, "outside_domain": outside,
            "outside_row_numbers": outside_rows}


def check_functional_dependency(data_rows: list[dict[str, str]], key_columns: list[str],
                                value_column: str) -> dict:
    """NADEEF 思路的函数依赖检查。对声明的联合键检查是否出现多个值；空键或空值单独计数，返回冲突组和记录数。"""
    _columns(data_rows, key_columns)
    _columns(data_rows, [value_column])
    if len(set(key_columns)) != len(key_columns) or value_column in key_columns:
        raise ValueError("键字段须互不重复，且不含被检查字段")
    first_values: dict[tuple[str, ...], str] = {}
    conflict_keys: set[tuple[str, ...]] = set()
    skipped = 0
    for row in data_rows:
        key = tuple(row[c] for c in key_columns)
        value = row[value_column]
        if any(_blank(v) for v in key) or _blank(value):
            skipped += 1
        elif first_values.setdefault(key, value) != value:
            conflict_keys.add(key)
    conflict_rows = 0
    sample: list[int] = []
    for index, row in enumerate(data_rows, 1):
        if not _blank(row[value_column]) and tuple(row[c] for c in key_columns) in conflict_keys:
            conflict_rows += 1
            _sample(sample, index)
    return {"rows": len(data_rows), "skipped_incomplete": skipped, "checked_keys": len(first_values),
            "conflict_keys": len(conflict_keys), "conflict_rows": conflict_rows,
            "conflict_row_numbers": sample}


def profile_source_completeness(data_rows: list[dict[str, str]], source_column: str,
                                value_column: str) -> dict:
    """DQe-c 思路的分来源完整性。空白算缺失，返回来源首次出现行号及非空数/分母；仅展示前 32 组，空来源另计。"""
    _columns(data_rows, [source_column, value_column])
    if source_column == value_column:
        raise ValueError("来源字段和测量字段须不同")
    groups: dict[str, dict[str, int]] = {}
    missing_source = 0
    for index, row in enumerate(data_rows, 1):
        source = row[source_column]
        if _blank(source):
            missing_source += 1
            continue
        if source not in groups:
            groups[source] = {"source_first_row": index, "rows": 0, "nonmissing": 0}
        groups[source]["rows"] += 1
        groups[source]["nonmissing"] += int(not _blank(row[value_column]))
    return {"rows": len(data_rows), "missing_source": missing_source, "group_count": len(groups),
            "omitted_groups": max(0, len(groups) - _GROUP_LIMIT),
            "groups": list(islice(groups.values(), _GROUP_LIMIT))}


def compare_linked_values(left_rows: list[dict[str, str]], right_rows: list[dict[str, str]],
                          left_keys: list[str], right_keys: list[str], left_value: str,
                          right_value: str) -> dict:
    """Matelda 思路的跨表依赖检查。精确连接业务键并比较指定属性；右侧多值、空键、无匹配和证据不足各自计数。"""
    if len(left_keys) != len(right_keys) or len(set(left_keys)) != len(left_keys) or len(set(right_keys)) != len(right_keys):
        raise ValueError("两侧连接键须数量一致，且各自互不重复")
    _columns(left_rows, left_keys)
    _columns(right_rows, right_keys)
    _columns(left_rows, [left_value])
    _columns(right_rows, [right_value])
    values: dict[tuple[str, ...], set[str]] = defaultdict(set)
    right_missing_keys = 0
    for row in right_rows:
        key = tuple(row[c] for c in right_keys)
        if any(_blank(v) for v in key):
            right_missing_keys += 1
            continue
        values[key].add(row[right_value])
    counts = dict(matched_equal=0, conflicting=0, missing_key=0, no_link=0,
                  ambiguous_reference=0, insufficient_value=0)
    sample: list[int] = []
    for index, row in enumerate(left_rows, 1):
        key = tuple(row[c] for c in left_keys)
        if any(_blank(v) for v in key):
            counts["missing_key"] += 1
            continue
        choices = values.get(key)
        if choices is None:
            counts["no_link"] += 1
        elif len(choices) > 1:
            counts["ambiguous_reference"] += 1
        elif _blank(row[left_value]) or _blank(next(iter(choices))):
            counts["insufficient_value"] += 1
        elif row[left_value] in choices:
            counts["matched_equal"] += 1
        else:
            counts["conflicting"] += 1
            _sample(sample, index)
    return {"left_rows": len(left_rows), "right_rows": len(right_rows),
            "right_missing_keys": right_missing_keys, **counts, "conflict_row_numbers": sample}


def _decimal(text: str) -> Decimal | None:
    try:
        number = Decimal(text)
    except (InvalidOperation, ValueError):
        return None
    return number if number.is_finite() else None


def validate_candidate_rule(data_rows: list[dict[str, str]], column: str, rule: dict) -> dict:
    """验证主 Agent 提议的 LLM-DQR 风格规则。仅接收 {"kind":"required"}、{"kind":"numeric_range","min":"0","max":"1"} 或 {"kind":"one_of","values":["A"]}，区间含两端。"""
    _columns(data_rows, [column])
    kind = rule.get("kind")
    values: set[str] = set()
    if kind == "numeric_range":
        if set(rule) != {"kind", "min", "max"} or not all(isinstance(rule[k], str) for k in ("min", "max")):
            raise ValueError("numeric_range 需要文本形式的 min 和 max")
        lower, upper = _decimal(rule["min"]), _decimal(rule["max"])
        if lower is None or upper is None or lower > upper:
            raise ValueError("区间上下限须为有限数值且顺序正确")
    elif kind == "one_of":
        if set(rule) != {"kind", "values"} or not isinstance(rule["values"], list) or not rule["values"]:
            raise ValueError("one_of 需要非空的 values 文本列表")
        if not all(isinstance(v, str) and not _blank(v) for v in rule["values"]):
            raise ValueError("one_of 的每个选项必须是非空文本")
        values = set(rule["values"])
    elif kind != "required" or set(rule) != {"kind"}:
        raise ValueError("仅支持 required、numeric_range、one_of 规则及其声明的参数")
    skipped = violations = nonnumeric = 0
    sample: list[int] = []
    for index, row in enumerate(data_rows, 1):
        value = row[column]
        if kind == "required":
            failed = _blank(value)
        elif _blank(value):
            skipped += 1
            continue
        elif kind == "one_of":
            failed = value not in values
        else:
            number = _decimal(value)
            failed = number is None or number < lower or number > upper
            nonnumeric += int(number is None)
        if failed:
            violations += 1
            _sample(sample, index)
    return {"kind": kind, "rows": len(data_rows), "evaluated": len(data_rows) - skipped,
            "skipped_blank": skipped, "violations": violations, "nonnumeric": nonnumeric,
            "violation_row_numbers": sample}


TOOLS = (
    (ehr_observation_mask, "ehrapy", "项目自实现"),
    (audit_coded_field, "dataquieR 2", "项目自实现"),
    (check_functional_dependency, "NADEEF", "项目自实现"),
    (profile_source_completeness, "DQe-c", "项目自实现"),
    (compare_linked_values, "Matelda", "项目自实现"),
    (validate_candidate_rule, "LLM-DQR", "项目自实现"),
)
