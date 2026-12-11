"""Review proposed single-column repairs before the agent accepts them."""
from collections import defaultdict


def audit_proposed_replacements(
    before_rows: list[dict[str, str]],
    after_rows: list[dict[str, str]],
    example_rows: list[dict[str, str]],
    key_columns: list[str],
    value_column: str,
    observed_column: str,
    corrected_column: str,
) -> dict:
    """TabClean 思路的项目验证步骤：按唯一键核对单列改动与成对样例，返回证据计数和异常行序号。"""
    if not key_columns or len(set(key_columns)) != len(key_columns) or value_column in key_columns:
        raise ValueError("需要唯一且独立于被修复列的键字段")
    if observed_column == corrected_column:
        raise ValueError("示例需要分别指定修改前后的字段")
    supported = defaultdict(set)
    for row in example_rows:
        supported[row[observed_column]].add(row[corrected_column])

    def index(rows):
        result = {}
        for number, row in enumerate(rows, 1):
            key = tuple(row[column] for column in key_columns)
            if not all(part.strip() for part in key) or key in result:
                raise ValueError("存在空键或重复键，无法按记录判断修复")
            result[key] = (number, row[value_column])
        return result

    before, after = index(before_rows), index(after_rows)
    counts = dict(unchanged=0, supported=0, ambiguous=0, unsupported=0)
    review = []
    for key in before.keys() & after.keys():
        old = before[key][1]
        number, new = after[key]
        if old == new:
            counts["unchanged"] += 1
            continue
        alternatives = supported.get(old, set())
        if alternatives == {new}:
            counts["supported"] += 1
        else:
            counts["ambiguous" if len(alternatives) > 1 and new in alternatives else "unsupported"] += 1
            review.append(number)
    return {**counts, "inserted_rows": len(after.keys() - before.keys()),
            "deleted_rows": len(before.keys() - after.keys()), "review_rows": sorted(review)[:20]}


TOOLS = [(audit_proposed_replacements, "TabClean", "项目自实现")]
