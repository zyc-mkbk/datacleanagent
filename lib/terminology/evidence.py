"""Read one prior relationship result without loading any knowledge source."""

import json
from .runtime import digest


def evidence(folder, item):
    """View one saved item without loading the ontology or starting a model."""
    path = folder / "knowledge.json"
    summary = json.loads((folder / "summary.json").read_bytes())
    expected = summary.get("knowledge_sha256")
    if expected and digest(path) != expected:
        raise ValueError("知识关联文件已更改，请核对原始批次")
    data = json.loads(path.read_bytes())
    code = data["items"].get(item)
    if not code:
        raise ValueError("此批次没有该项目的已核验关系，请检查项目代号与映射状态")
    term = data["terms"].get(code)
    if not term or term["id"] != code or term["version"] != summary["version"]:
        raise ValueError("关系记录不完整或本体版本不一致")
    return dict(item=item, ontology=summary["url"], checksum_verified=bool(expected), **term)
