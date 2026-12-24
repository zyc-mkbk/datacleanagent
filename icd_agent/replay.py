"""Offline replay. Requires only the standard library, codes.py and a sealed rule file."""

from hashlib import sha256
import json
from pathlib import Path
from types import MappingProxyType

from .codes import code_key, coding_version


def digest(data):
    return sha256(json.dumps(data, sort_keys=True, ensure_ascii=False,
                             separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def verified(path, kind, expected=None):
    packet = json.loads(Path(path).read_bytes())
    data = packet["data"]
    if (digest(data) != packet["sha256"] or data["kind"] != kind
            or (expected is not None and packet["sha256"] != expected)):
        raise ValueError("ICD 记录校验失败")
    return data


class FrozenRules:
    """Explicit decisions only. A miss, malformed code or wrong version never implies exclusion."""

    def __init__(self, path, *, expected_sha256=None):
        data = verified(path, "frozen-v1", expected_sha256)
        if any(v not in ("include", "exclude") for v in data["rules"].values()):
            raise ValueError("无效的冻结规则")
        self.rules = MappingProxyType(data["rules"])

    def classify(self, version, code):
        try:
            key = coding_version(version) + ":" + code_key(version, code)
        except ValueError:
            return "review"
        return self.rules.get(key, "review")
