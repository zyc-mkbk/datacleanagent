"""Resolve pinned benchmark inputs without exposing private tables to the worker."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
PROFILES = json.loads(Path(__file__).with_name("profiles.json").read_text(encoding="utf-8"))
SKILLS = {
    "correction_intra_table_errors", "correction_entity_alignment_errors",
    "correction_cross_table_errors", "correction_task_oriented_errors",
}
PRIVATE_NAMES = {"modification_log.csv", "mimic_native_error_log.csv", "verify_report.json", "cell_diff.jsonl"}


def digest(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


@dataclass(frozen=True)
class Inputs:
    profile: str
    dataset: Path
    view: Path

    @classmethod
    def resolve(cls, name: str, data_root: Path, view: Path | None = None):
        spec = PROFILES[name]
        root = data_root.expanduser().resolve()
        return cls(name, (root / spec["dataset"]).resolve(),
                   (view or root / spec["view"]).expanduser().resolve())

    @property
    def spec(self):
        return PROFILES[self.profile]

    @property
    def mimic(self):
        return self.spec["family"] == "mimic"

    @property
    def split(self):
        return self.dataset / ("test" if self.mimic else "correction")

    @property
    def paths(self):
        return {
            "train-raw": self.view / "train/raw",
            "train-reference": self.view / "train/reference",
            "validation-raw": self.view / "validation/raw",
            "validation-gold": self.view / ("validation/reference" if self.mimic else "validation/gold"),
            "test-raw": self.split / "raw",
            "test-gold": self.split / ("reference" if self.mimic else "reference_private"),
            "dataset-manifest": self.dataset / self.spec["dataset_manifest"],
            "evaluation-manifest": PROJECT / "evaluation_manifests" / self.spec["evaluation_manifest"],
            "prompt-file": PROJECT / "prompts" / self.spec["prompt"],
        }

    def issues(self, *, error_scores: bool = True) -> list[str]:
        found = []
        paths = self.paths
        for arg in ("train-raw", "train-reference", "validation-raw", "validation-gold", "test-raw", "test-gold"):
            p = paths[arg]
            if not p.is_dir():
                found.append(f"{arg} 缺少目录 {p}")
                continue
            try:
                tables = list(safe_tables(p))
                if not tables:
                    found.append(f"{arg} 没有表 {p}")
            except ValueError as exc:
                found.append(str(exc))
        files = [(paths[arg], self.spec[key]) for arg, key in (
            ("dataset-manifest", "dataset_manifest_sha256"), ("prompt-file", "prompt_sha256"),
            ("evaluation-manifest", "evaluation_manifest_sha256"),
        )]
        files.extend((base / "keys.csv", self.spec["keys_sha256"][split]) for split, base in (
            ("train", self.view / "train"), ("validation", self.view / "validation"), ("test", self.split),
        ))
        for path, expected in files:
            if not path.is_file():
                found.append(f"缺少文件 {path}")
            elif digest(path) != expected:
                found.append(f"版本哈希不符 {path}")
        if paths["evaluation-manifest"].is_file():
            expected = json.loads(paths["evaluation-manifest"].read_text())["files"]
            for ref in ("train-reference", "validation-gold", "test-gold"):
                if paths[ref].is_dir():
                    for name in expected:
                        if not (paths[ref] / name).is_file():
                            found.append(f"{ref} 缺少评分表 {name}")
        for split in ("train", "validation"):
            folder = self.view / split
            reference = "gold" if split == "validation" and not self.mimic else "reference"
            if folder.is_dir():
                allowed = {"raw", reference, "keys.csv", ".DS_Store"}
                if any(p.name not in allowed for p in folder.iterdir()):
                    found.append(f"{split} 视图包含未授权文件")
            # Both injection tiers can share exactly the same patient keys.
            # Match a separate development view against the selected source as well.
            for role in ("raw", reference):
                current, source = folder / role, self.dataset / split / role
                if current.is_dir() and current != source:
                    try:
                        if not source.is_dir() or not same_tables(current, source):
                            found.append(f"{split}/{role} 的视图与所选数据档位不匹配")
                    except (OSError, ValueError) as exc:
                        found.append(str(exc))
        if error_scores:
            private_files = ([self.split / "modification_log.csv", self.split / "mimic_native_error_log.csv"]
                             if self.mimic else [self.dataset / "host_private/cell_diff.jsonl"])
            for p in private_files:
                if not p.is_file():
                    found.append(f"错误级评分缺少 {p}")
        registered = {p.parent.name for p in (PROJECT / "skills").glob("*/SKILL.md")}
        if registered != SKILLS:
            found.append("正式 skills 目录与四个登记技能不一致")
        return found


def safe_tables(directory: Path):
    """Enumerate regular data files only, without opening data records."""
    if directory.is_symlink() or directory.resolve() != directory:
        raise ValueError(f"视图目录使用了符号链接 {directory}")
    for p in directory.rglob("*"):
        if p.is_symlink():
            raise ValueError(f"数据目录包含符号链接 {p}")
        if p.is_dir() or p.name == ".DS_Store":
            continue
        if not p.is_file() or p.name in PRIVATE_NAMES or p.suffix.lower() != ".csv":
            raise ValueError(f"数据目录包含非授权文件 {p}")
        yield p


def same_tables(view: Path, source: Path) -> bool:
    expected = {p.relative_to(source): p for p in safe_tables(source)}
    actual = {p.relative_to(view): p for p in safe_tables(view)}
    if actual.keys() != expected.keys():
        return False
    return all(
        p.samefile(expected[name])
        or (p.stat().st_size == expected[name].stat().st_size and digest(p) == digest(expected[name]))
        for name, p in actual.items()
    )


def prepare_view(inputs: Inputs, dest: Path):
    """Install a fresh external development view, publishing only complete trees."""
    if not inputs.mimic:
        raise ValueError("校正类配置已有独立的公开数据切分")
    dest = dest.expanduser().resolve()
    # The data root may be mounted inside the checkout. Keep code and source splits isolated.
    if dest.is_relative_to(PROJECT) and dest.parent != PROJECT / "datasets" / "val_views":
        raise ValueError("项目内的开发视图必须是 datasets/val_views 的独立子目录")
    if dest.is_relative_to(inputs.dataset) or inputs.dataset.is_relative_to(dest):
        raise ValueError("开发视图与源数据集不能重叠")
    if dest.exists():
        raise FileExistsError(f"视图已存在 {dest}")
    index = inputs.dataset / inputs.spec["dataset_manifest"]
    if digest(index) != inputs.spec["dataset_manifest_sha256"]:
        raise ValueError("源数据 manifest 哈希不符")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".preparing-", dir=dest.parent) as tmp:
        stage = Path(tmp) / "view"
        for split in ("train", "validation"):
            source = inputs.dataset / split
            base = stage / split
            base.mkdir(parents=True)
            keys = source / "keys.csv"
            if keys.is_symlink() or digest(keys) != inputs.spec["keys_sha256"][split]:
                raise ValueError(f"{split} keys 文件不匹配")
            shutil.copyfile(keys, base / keys.name)
            for name in ("raw", "reference"):
                root = source / name
                tables = list(safe_tables(root))
                if not tables:
                    raise ValueError(f"缺少 {root} 中的表")
                for table in tables:
                    target = base / name / table.relative_to(root)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(table, target)
        # mkdir reserves an unused target; rename replaces only our empty directory.
        dest.mkdir()
        try:
            os.replace(stage, dest)
        except BaseException:
            dest.rmdir()
            raise
