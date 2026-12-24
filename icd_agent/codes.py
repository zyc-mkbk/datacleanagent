"""Diagnosis syntax shared by development and stand-alone replay (standard library only)."""

import re


def coding_version(value):
    if str(value) not in ("9", "10"):
        raise ValueError("必须指定诊断编码版本 9 或 10")
    return str(value)


def code_key(version, value, *, allow_prefix=False):
    """Preserve leading zeros. Allow explicit categories, not arbitrary text or patient fields."""
    version = coding_version(version)
    if not isinstance(value, str) or not value.isascii():
        raise ValueError("编码必须是 ASCII 字符串")
    value = value.strip().upper()
    star = allow_prefix and value.endswith("*")
    if star:
        value = value[:-1].removesuffix(".")
    split = 4 if version == "9" and value.startswith("E") else 3
    # Some CMS v32 codes are distributed with a terminal dot (e.g. E846.).
    if (split == 4 and len(value) == 5) or (version == "9" and value == "V08."):
        value = value.removesuffix(".")
    key = value.replace(".", "")
    if "." in value and (len(key) <= split or value != key[:split] + "." + key[split:]):
        raise ValueError("诊断编码小数点位置不正确")
    pattern = r"(?:[0-9V][0-9]{2,4}|E[0-9]{3,4})" if version == "9" else r"(?:[A-Z][0-9]|QA)[A-Z0-9]{1,5}"
    if not re.fullmatch(pattern, key):
        raise ValueError("仅接受指定版本的诊断编码，类别请用显式星号")
    return key + ("*" if star else "")
