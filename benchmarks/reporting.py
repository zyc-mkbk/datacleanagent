"""Host-only post-replay scoring, using only the selected run and its private split."""
from __future__ import annotations

import fcntl
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from .profiles import PROJECT, Inputs, digest

OLD_FLAGS = ["--no-recover-clean-key", "--keep-rows-not-in-gold"]
CALIBERS = {
    "goldv29": ["--clean-from-gold"],
    "v29": [], "str": ["--string-compare"], "oldsw": OLD_FLAGS,
    "old": [*OLD_FLAGS, "--string-compare"],
    "goldstr": ["--clean-from-gold", "--string-compare"],
    "goldold": ["--clean-from-gold", *OLD_FLAGS, "--string-compare"],
}


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def checked_result(inputs: Inputs, run_dir: Path):
    val = run_dir / "validation"
    host = run_dir / "test/host"
    meta = read_json(host / "run_manifest.json")
    report = read_json(host / "run_report.json")
    source = read_json(val / "host/run_manifest.json")
    snapshot = meta.get("frozen_snapshot_sha256")
    if not (
        report.get("status") == "SUCCESS" and report.get("scored") is True
        and report.get("test_execution_count") == 1
        and Path(meta["validation_experiment"]).resolve() == val.resolve()
        and Path(meta["test_raw"]).resolve() == inputs.paths["test-raw"]
        and meta.get("evaluation_manifest_sha256") == inputs.spec["evaluation_manifest_sha256"]
        and source.get("prompt_sha256") == inputs.spec["prompt_sha256"]
        and source.get("dataset_manifest_sha256") == inputs.spec["dataset_manifest_sha256"]
        and source.get("evaluation_manifest_sha256") == inputs.spec["evaluation_manifest_sha256"]
        and snapshot and snapshot == report.get("frozen_snapshot_sha256")
    ):
        raise ValueError("测试重放报告与本次配置、冻结快照或验证运行不匹配")
    result = host / "test_result_package"
    if Path(report["result_package"]).resolve() != result or result.is_symlink() or not result.is_dir():
        raise ValueError("测试结果包不属于本次运行")
    for key, field in (("dataset-manifest", "dataset_manifest_sha256"), ("evaluation-manifest", "evaluation_manifest_sha256")):
        if digest(inputs.paths[key]) != inputs.spec[field]:
            raise ValueError(f"宿主评分文件版本不匹配 {key}")
    if digest(inputs.split / "keys.csv") != inputs.spec["keys_sha256"]["test"]:
        raise ValueError("测试切分 keys 不匹配")
    return host, result, snapshot


def scorer(module, *args):
    subprocess.run([sys.executable, "-m", f"scoring.{module}", *map(str, args)],
                   cwd=PROJECT, check=True)


def build_mimic_indexes(inputs: Inputs, result: Path, cache: Path):
    scorer("build_eval_cache", "--result-dir", result, "--ref-dir", inputs.paths["test-gold"],
           "--ds-key", inputs.profile, "--cache-dir", cache)


def mimic_reports(inputs: Inputs, result: Path, reports: Path, cache: Path, *,
                  names=None, modification_log: Path | None = None, completed=None, indexed=False):
    """Run the ordinary MIMIC definitions against one private result and one index."""
    requested = set(names) if names is not None else {*CALIBERS, "native_string"}
    if requested.intersection(CALIBERS):
        if not indexed:
            build_mimic_indexes(inputs, result, cache)
        log = ["--modification-log", modification_log] if modification_log else []
        for name, flags in CALIBERS.items():
            if name in requested:
                scorer("compute_error_metrics", "--dataset-dir", inputs.dataset, "--ds-key", inputs.profile,
                       "--cache-dir", cache, "--split", "test", "--out", reports / f"{name}.json", *flags, *log)
                if completed:
                    completed(name)
    if "native_string" in requested:
        cohort = inputs.spec["cohort"]
        if cohort in ("i48", "n18"):
            native = "eval_i48_native_cells"
            label = ["--label", cohort]
        else:
            native = "eval_native_cells"
            label = []
        scorer(native, "--dataset", inputs.dataset, "--result", result, "--split", "test",
               "--string-compare", "--out", reports / "native_string.json", *label)
        if completed:
            completed("native_string")


def score(inputs: Inputs, run_dir: Path):
    host, result, snapshot = checked_result(inputs, run_dir.resolve())
    output = host / "error_metrics"
    with (host / "score.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise ValueError("本次实验的错误级评分正在运行") from None
        if output.exists():
            if (read_json(output / "source.json").get("frozen_snapshot_sha256") != snapshot):
                raise ValueError("已有报告与当前快照不匹配")
            return output
        with tempfile.TemporaryDirectory(prefix=".scoring-", dir=host) as tmp:
            reports = Path(tmp) / "reports"
            reports.mkdir()
            if inputs.mimic:
                mimic_reports(inputs, result, reports, Path(tmp) / "indexes")
            else:
                files = read_json(inputs.paths["evaluation-manifest"])["files"]
                if len(files) != 1:
                    raise ValueError("校正类错误指标要求单输出表")
                filename, spec = next(iter(files.items()))
                key, = spec["key_columns"]
                scorer("correction_error_metrics", "--diff", inputs.dataset / "host_private/cell_diff.jsonl",
                       "--result", result / filename, "--gold", inputs.paths["test-gold"] / filename,
                       "--split", "correction", "--key", key, "--out", reports / "correction.json")
            (reports / "source.json").write_text(json.dumps({
                "profile": inputs.profile, "frozen_snapshot_sha256": snapshot,
                "evaluation_manifest_sha256": inputs.spec["evaluation_manifest_sha256"],
                "prompt_sha256": inputs.spec["prompt_sha256"],
            }, indent=2) + "\n")
            reports.rename(output)
    return output
