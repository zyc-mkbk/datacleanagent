"""Evidence for an explicit diagnosis code set. No patient identifiers, records or free text."""

from .codes import code_key, coding_version
from .gem import DiagnosisGEM, provenance

LIMIT = 256
POLICY = "icd-cohort-v1"


def _list(value, *, optional=False):
    if not isinstance(value, list) or len(value) > LIMIT or (not optional and not value):
        raise ValueError("请传非空编码列表，每批最多 256 项")
    return value


def _patterns(gem, version, values):
    keys = set()
    for item in values:
        key = code_key(version, item, allow_prefix=True)
        if key.endswith("*"):
            if not gem.icd.diagnoses_by_prefix(version, key):
                raise ValueError("入组定义中的前缀没有可用明细码")
        elif gem.entry(version, key)["kind"] != "diagnosis":
            raise ValueError("入组定义要求已登记的明细码，类别需显式添加 *")
        keys.add(key)
    return sorted(keys)


def _definition(gem, spec):
    if not isinstance(spec, dict) or not {"version", "include"} <= spec.keys() <= {"version", "include", "exclude"}:
        raise ValueError("请仅提供目标版本、纳入编码和可选的排除编码")
    version = coding_version(spec["version"])
    return dict(version=version, include=_patterns(gem, version, _list(spec["include"])),
                exclude=_patterns(gem, version, _list(spec.get("exclude", []), optional=True)))


def _matches(definition, key):
    def hit(pattern):
        return key.startswith(pattern[:-1]) if pattern.endswith("*") else key == pattern

    return any(map(hit, definition["include"])) and not any(map(hit, definition["exclude"]))


def _candidates(gem, candidates):
    """An absent prefix produces a review row, never an empty negative response."""
    terms = {}
    normalized = []
    for item in _list(candidates):
        if not isinstance(item, dict) or set(item) != {"version", "code"}:
            raise ValueError("候选项只接受 version 和 code")
        version = coding_version(item["version"])
        key = code_key(version, item["code"], allow_prefix=True)
        normalized.append(dict(version=version, code=key))
        if key.endswith("*"):
            leaves = gem.icd.diagnoses_by_prefix(version, key)
            rows = [dict(code=x["id"], version=version, title=x["name"], kind="diagnosis")
                    for x in leaves]
            if not rows:
                rows = [dict(version=version, code=key, title=None, kind="not_found")]
        else:
            rows = [gem.entry(version, key)]
        for row in rows:
            row_id = version + ":" + row["code"].replace(".", "")
            terms.setdefault(row_id, dict(id=row_id, **row, requested_by=[]))
            if key not in terms[row_id]["requested_by"]:
                terms[row_id]["requested_by"].append(key)
        if len(terms) > LIMIT:
            raise ValueError("展开后超过 256 个诊断码，请分批查询")
    return normalized, terms


def _decision(term, definition, gem):
    """Only a direct code or one non-approximate, still assignable forward target can decide."""
    targets, reasons, evidence = set(), [], []
    direction = "direct"
    status = term["kind"]
    if status != "diagnosis":
        reasons.append({"heading": "分类标题不能当作诊断明细码，请用 * 查下属编码",
                        "historical": "仅历史版存在，须核对适用年代",
                        "not_found": "词典未命中，不能据此排除"}[status])
    elif term["version"] == definition["version"]:
        targets.add(term["code"])
    else:
        response = gem.lookup(term["version"], term["code"])
        direction, status, evidence = response["direction"], response["status"], response["groups"]
        if direction == "reverse_index":
            targets.update(g["source"]["code"] for g in evidence)
            reasons.append("仅反查正向索引，不能推定反向等价" if targets else "反向索引无命中，不能据此排除")
        elif status == "no_map":
            reasons.append("官方标为 NoDx，无可接受映射")
        elif not evidence:
            reasons.append("缺少映射证据")
        else:
            entries = evidence[0]["entries"]
            targets.update(e["target"] for e in entries if e["target"])
            if any(e["approximate"] for e in entries):
                reasons.append("近似映射")
            if len(targets) > 1:
                reasons.append("存在多个目标码")
            if any(e["combination"] for e in entries):
                reasons.append("组合映射，须在同一情景的每个选择列表中各取一码")
            if any(e.get("current_kind") != "diagnosis" for e in entries):
                reasons.append("历史目标码在现行词典中已缺失或变为标题")
            elif any(e["current_title"] != e["title_fy2018"] for e in entries):
                reasons.append("历史与现行编码名称有变化，须核对版本")
    hits = {code for code in targets if _matches(definition, code.replace(".", ""))}
    # Scope describes candidate strings only. It never resolves approximate or combined mappings.
    scope = "unknown" if not targets else "all" if targets == hits else "partial" if hits else "none"
    if reasons or len(targets) != 1:
        verdict, reason = "review", "，".join(reasons) or "无法唯一确定目标码"
    else:
        verdict = "supported" if hits else "unsupported"
        reason = ("同版本明细码" if direction == "direct" else "唯一非近似正向映射")
        reason += "符合给定编码范围" if hits else "不符合给定编码范围"
    return dict(**term, direction=direction, mapping_status=status, candidates=sorted(targets),
                matching=sorted(hits), candidate_scope=scope, verdict=verdict,
                reason=reason, evidence=evidence)


def assess(definition, candidates, *, gem=None):
    """A structured, versioned consultation. Caller chooses all eventual rule adoptions."""
    gem = gem or DiagnosisGEM()
    definition = _definition(gem, definition)
    requests, terms = _candidates(gem, candidates)
    rows = [_decision(terms[key], definition, gem) for key in sorted(terms)]
    return dict(policy=POLICY, definition=definition, requested=requests, rows=rows,
                provenance=provenance(), dictionary_model_requests=0)
