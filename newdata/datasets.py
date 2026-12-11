"""Register host-local CSV datasets for validation followed by unscored replay."""
from __future__ import annotations

import csv
import errno
import gzip
import itertools
import json
import os
from pathlib import Path
import re
import shutil
import stat
import tempfile
import unicodedata
import uuid
import zlib

from .prompt_templates import select_template

ROOTS = {
    "train_raw": "训练原始数据",
    "train_reference": "训练参考数据",
    "val_raw": "验证原始数据",
    "val_reference": "验证参考数据",
    "test_raw": "待清洗数据",
}
SUFFIXES = (".csv", ".csv.gz", ".tsv", ".tsv.gz")
SPEC_ID = re.compile(r"live-[0-9a-f]{32}")
PRIVATE_NAMES = {"host_private", "modification_log.csv", "mimic_native_error_log.csv"}
SAVED_FIELDS = (*ROOTS, "name", "instructions", "prompt_template_id", "key_columns", "tables")


def _overlap(left: Path, right: Path) -> bool:
    return left == right or left in right.parents or right in left.parents


def _always_readable_roots():
    # The worker can read its application and operating-system runtime trees.
    project = Path(__file__).resolve().parents[1]
    roots = [project / name for name in ("agent", "lib", "skills")]
    return [*roots, *map(Path, ("/usr", "/System", "/bin", "/sbin", "/private/etc", "/private/var/select"))]


def _roots(payload, state=None):
    roots = {}
    for key, label in ROOTS.items():
        value = payload.get(key)
        if not isinstance(value, str) or not value.strip() or "\x00" in value:
            raise ValueError(f"请填写{label}目录。")
        path = Path(value).expanduser()
        if not path.is_absolute() or path.is_symlink() or not path.is_dir():
            raise ValueError(f"{label}需要本机存在的绝对目录路径，所选目录不能是符号链接。")
        roots[key] = path.resolve(strict=True)
        if state and _overlap(roots[key], Path(state).resolve()):
            raise ValueError(f"{label}与登记状态目录重叠，请单独选择数据目录。")
    for (key, left), (other, right) in itertools.combinations(roots.items(), 2):
        # samefile also handles case-insensitive filesystem aliases.
        if _overlap(left, right) or any(left.samefile(p) for p in (right, *right.parents)) or any(
            right.samefile(p) for p in left.parents
        ):
            raise ValueError(f"{ROOTS[key]}与{ROOTS[other]}是相同或相互嵌套的目录，请分别选择。")
    for key in ("val_reference", "test_raw"):
        if any(_overlap(roots[key], path.resolve()) for path in _always_readable_roots()):
            raise ValueError(f"{ROOTS[key]}位于运行时可读取的系统或代码目录，请使用独立数据目录。")
    return roots


def _columns(path, relative):
    compressed = path.name.casefold().endswith(".gz")
    delimiter = "\t" if path.name.casefold().endswith((".tsv", ".tsv.gz")) else ","
    try:
        # Match workflow.reference_evaluation._table_columns, including exact column spelling.
        opener = gzip.open if compressed else open
        with opener(path, "rt", encoding="utf-8", newline="") as handle:
            header = next(csv.reader(handle, delimiter=delimiter, strict=True), [])
    except (OSError, EOFError, UnicodeError, csv.Error, zlib.error) as exc:
        raise ValueError(f"验证参考表 {relative} 的 UTF-8 表头读取失败。") from exc
    if not header or any(not column.strip() or "\x00" in column for column in header):
        raise ValueError(f"验证参考表 {relative} 需要非空的列名。")
    if len(set(header)) != len(header):
        raise ValueError(f"验证参考表 {relative} 有重复列名，无法确定对齐键。")
    return header


def _raise_walk_error(exc):
    raise exc


def _inspect_roots(roots, *, require_self_contained_links=False):
    tables = []
    # Multiple hard links within one input are fine; the same inode in two splits is not.
    links = {}
    link_counts = {}
    for key, root in roots.items():
        label = ROOTS[key]
        count = 0
        for directory, dirs, files in os.walk(root, onerror=_raise_walk_error, followlinks=False):
            for name in dirs + files:
                path = Path(directory, name)
                item = path.lstat()
                relative = path.relative_to(root).as_posix()
                if not (stat.S_ISDIR(item.st_mode) or stat.S_ISREG(item.st_mode)):
                    raise ValueError(f"{label}内含符号链接或特殊文件：{relative}。")
                if name.casefold() in PRIVATE_NAMES:
                    raise ValueError(f"{label}内含私有评分资料：{relative}。请选择独立的数据目录。")
                if stat.S_ISDIR(item.st_mode) or name == ".DS_Store":
                    continue
                if not name.casefold().endswith(SUFFIXES):
                    raise ValueError(f"{label}内文件 {relative} 格式不支持；请使用 CSV、TSV 或其 .gz 文件。")
                if item.st_nlink > 1:
                    inode = (item.st_dev, item.st_ino)
                    previous = links.setdefault(inode, key)
                    found, _ = link_counts.get(inode, (0, 0))
                    link_counts[inode] = (found + 1, item.st_nlink)
                    if previous != key:
                        raise ValueError(f"{ROOTS[previous]}与{label}共享硬链接文件，请使用独立数据。")
                count += 1
                if key == "val_reference":
                    tables.append({"name": relative, "columns": _columns(path, relative)})
        if not count:
            raise ValueError(f"{label}目录中没有 CSV 或 TSV 数据表。")
    if require_self_contained_links and any(found != total for found, total in link_counts.values()):
        raise ValueError("待清洗数据包含指向输入目录之外的硬链接。")
    return sorted(tables, key=lambda table: table["name"])


def inspect_target(path):
    """Recheck the frozen application's input without opening any development split."""
    if not path.is_absolute() or path.is_symlink() or not path.is_dir():
        raise ValueError("待清洗数据需要本机存在的独立绝对目录。")
    _inspect_roots({"test_raw": path}, require_self_contained_links=True)


def _inspect(payload, state=None):
    try:
        roots = _roots(payload, state)
        return roots, _inspect_roots(roots)
    except (OSError, RuntimeError) as exc:
        raise ValueError("输入目录不可读或内容已变化，请检查本机目录及访问权限后重试。") from exc


def _only_supported_fields(payload):
    if set(payload) - {*ROOTS, "name", "key_columns", "instructions", "prompt_template_id"}:
        raise ValueError("真实清洗仅接受五个输入目录、名称、任务模板、用户说明和验证对齐键。")


def inspect_inputs(payload):
    """Validate directory boundaries and list only validation reference filenames/headers."""
    _only_supported_fields(payload)
    _, tables = _inspect(payload)
    return {"tables": tables}


def _keys(config, tables):
    if not isinstance(config, dict) or set(config) != {table["name"] for table in tables}:
        raise ValueError("请为每张验证参考表选择一个或多个对齐键。")
    for table in tables:
        keys = config[table["name"]]
        if (not isinstance(keys, list) or not keys or
                any(not isinstance(k, str) or k not in table["columns"] for k in keys)
                or len(keys) != len(set(keys))):
            raise ValueError(f"表 {table['name']} 的对齐键为空、重复或已不在表头中。")
    return config


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def list_registered(state):
    parent = Path(state) / "datasets"
    if not parent.exists():
        return []
    specs = [_json(d / "spec.json") for d in parent.iterdir() if SPEC_ID.fullmatch(d.name) and d.is_dir()]
    return sorted(specs, key=lambda spec: spec["name"].casefold())


def _existing(dest, spec):
    previous = _json(dest / "spec.json")
    if all(previous.get(k) == spec.get(k) for k in SAVED_FIELDS):
        return previous
    raise FileExistsError("已有同名数据集且配置不同，请使用不同名称。")


def register(state, payload):
    _only_supported_fields(payload)
    name = payload.get("name")
    if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 80
            or not name.strip().isprintable()):
        raise ValueError("请填写 1 至 80 个可显示字符的数据集名称。")
    name = name.strip()
    template_id = payload.get("prompt_template_id", "correction_v1")
    select_template(template_id)
    instructions = payload.get("instructions", "")
    if (not isinstance(instructions, str) or len(instructions) > 12000 or
            any(not c.isprintable() and c not in "\t\r\n" for c in instructions)):
        raise ValueError("任务说明最多 12000 个字符，可使用换行。")
    roots, tables = _inspect(payload, state)
    keys = _keys(payload.get("key_columns"), tables)
    stable_name = unicodedata.normalize("NFKC", name).casefold()
    identifier = "live-" + uuid.uuid5(uuid.NAMESPACE_URL, "datacleanagent:local-dataset:" + stable_name).hex
    parent = Path(state).resolve() / "datasets"
    parent.mkdir(parents=True, mode=0o700, exist_ok=True)
    dest = parent / identifier
    spec = {key: str(path) for key, path in roots.items()}
    spec["prompt_template_id"] = template_id
    spec.update(id=identifier, name=name, instructions=instructions.strip(), tables=tables, key_columns=keys,
                evaluation_manifest=str(dest / "evaluation_manifest.json"),
                dataset_manifest=str(dest / "dataset_manifest.json"), spec_path=str(dest / "spec.json"))
    if dest.exists():
        return _existing(dest, spec)
    files = {t["name"]: {"key_columns": keys[t["name"]]} for t in tables}
    # Publish the spec and both manifests together. Listing ignores staging directories.
    stage = Path(tempfile.mkdtemp(prefix=".register-", dir=parent))
    try:
        for filename, body in [
            ("spec.json", spec),
            ("evaluation_manifest.json", {"schema_version": 1, "files": files, "include_reference_csv": True}),
            ("dataset_manifest.json", {"schema_version": 1, "name": name, "mode": "unscored_application",
                                       "output_tables": tables}),
        ]:
            (stage / filename).write_text(json.dumps(body, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        try:
            stage.rename(dest)
        except OSError as exc:
            if exc.errno not in {errno.EEXIST, errno.ENOTEMPTY}:
                raise
            return _existing(dest, spec)
        return spec
    finally:
        if stage.exists():
            shutil.rmtree(stage)


def check_inputs(spec):
    """Repeat eligibility checks so a moved input or changed schema disables launch."""
    checks = [{"label": label, "path": spec[key], "ok": Path(spec[key]).is_dir()}
              for key, label in ROOTS.items()]
    for key, label in [("spec_path", "数据集登记"), ("evaluation_manifest", "验证评分配置"),
                       ("dataset_manifest", "数据集描述")]:
        checks.append({"label": label, "path": spec[key], "ok": Path(spec[key]).is_file()})
    if not all(c["ok"] for c in checks):
        return checks
    try:
        _, tables = _inspect(spec, Path(spec["spec_path"]).parents[2])
        if tables != spec["tables"]:
            raise ValueError("验证参考表的表头已变化，请重新登记数据集。")
        _keys(spec["key_columns"], tables)
    except ValueError as exc:
        checks.append({"label": "输入预检", "path": str(exc), "ok": False})
    return checks
