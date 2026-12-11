"""Learn a validation pipeline, then apply its frozen rules once to unlabeled input."""
from __future__ import annotations

import asyncio
import csv
import gzip
import hashlib
import json
from pathlib import Path
import shutil
import sys
import time

from agent.harness import ValidationHarness, ValidationHarnessConfig, directory_sha256, validate_plain_directory_tree
from agent.terminal import run_with_terminal_signals
from agent.harness_sandbox import recursive_paths_overlap, require_path_isolated, sandbox_visible_recursive_roots
from agent.test_harness import (
    ReplayRequest, _atomic_json, _prepare_frozen_experiment, _run_frozen_replay, _verify_frozen_unchanged,
)
from . import datasets
from .prompt_templates import select_template

PROJECT = Path(__file__).resolve().parents[1]
INPUTS = ("train_raw", "train_reference", "val_raw", "val_reference", "test_raw")
FORMATS = (".csv", ".csv.gz", ".tsv", ".tsv.gz")


def check_inputs(spec, experiment, spec_path):
    roots = [Path(spec[key]).expanduser() for key in INPUTS]
    visible = sandbox_visible_recursive_roots(PROJECT / "agent", PROJECT / "lib", PROJECT / "skills", experiment,
                                              *roots[:3], include_shell_state=True)
    private_files = [spec_path, Path(spec["evaluation_manifest"]), Path(spec["dataset_manifest"])]
    for hidden in [*roots[3:], *private_files]:
        require_path_isolated(hidden, visible, error_message="私有输入或配置与沙箱可见目录重叠")
    protected = (*roots, *private_files)
    if any(recursive_paths_overlap(path, experiment) for path in protected):
        raise ValueError("实验目录与输入重叠")
    if any(recursive_paths_overlap(path, other) for i, path in enumerate(roots) for other in roots[i+1:]):
        raise ValueError("数据分区必须彼此独立")


def spec_digest(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True, ensure_ascii=False).encode()).hexdigest()


async def validate(spec, experiment):
    template = select_template(spec["prompt_template_id"])
    instructions = spec.get("instructions", "")
    config = ValidationHarnessConfig(
        project_root=PROJECT, experiment_dir=experiment,
        train_raw=Path(spec["train_raw"]), train_reference=Path(spec["train_reference"]),
        validation_raw=Path(spec["val_raw"]), validation_gold=Path(spec["val_reference"]),
        private_test_raw=Path(spec["test_raw"]), evaluation_manifest=Path(spec["evaluation_manifest"]),
        dataset_manifest=Path(spec["dataset_manifest"]),
        skill_dirs=(PROJECT / "skills",), task_system_prompt=template.system_prompt,
    )
    prompt = instructions or "请按所选任务模板及训练参考表完成本次清洗。"
    result = await ValidationHarness(config).run(prompt)
    if result.status != "SUCCESS_REPRODUCIBLE":
        return False
    _atomic_json(experiment / "host/live_freeze.json", {
        "mode": "live_validation", "spec_sha256": spec_digest(spec),
        "frozen_snapshot_sha256": directory_sha256(result.reproducible_snapshot),
    })
    return True


def check_output(root, tables):
    """Check the delivery contract without using any expected test cell or row count."""
    validate_plain_directory_tree(root)
    expected = {table["name"]: table["columns"] for table in tables}
    files = {path.relative_to(root).as_posix(): path for path in root.rglob("*") if path.is_file()}
    if not expected or set(files) != set(expected):
        raise ValueError("输出表清单不符合已登记结构")
    # Large quoted fields are common in clinical notes; process one CSV record at a time.
    csv.field_size_limit(sys.maxsize)
    size = 0
    for name, path in files.items():
        if not name.lower().endswith(FORMATS):
            raise ValueError("结果包含不支持的表格式")
        opener = gzip.open if name.lower().endswith(".gz") else open
        delimiter = "\t" if name.lower().endswith((".tsv", ".tsv.gz")) else ","
        with opener(path, "rt", encoding="utf-8", newline="") as f:
            rows = csv.reader(f, delimiter=delimiter, strict=True)
            header = next(rows, None)
            if header != expected[name]:
                raise ValueError("输出表列名或顺序不符合已登记结构")
            if any(len(row) != len(header) for row in rows):
                raise ValueError("输出表存在字段数不一致的记录")
        size += path.stat().st_size
    return len(files), size


async def apply(spec, validation, experiment, replay_runner=_run_frozen_replay):
    proof = json.loads((validation / "host/live_freeze.json").read_text(encoding="utf8"))
    if proof.get("mode") != "live_validation" or proof.get("spec_sha256") != spec_digest(spec):
        raise ValueError("冻结快照与本次实际清洗配置不匹配")
    if recursive_paths_overlap(validation, experiment):
        raise ValueError("验证与交付实验目录重叠")
    host = experiment / "host"
    frozen = host / "frozen_snapshot"
    raw = Path(spec["test_raw"])
    datasets.inspect_target(raw)
    replay_roots = sandbox_visible_recursive_roots(experiment, raw, include_shell_state=True)
    for field in ("train_raw", "train_reference", "val_raw", "val_reference", "evaluation_manifest", "dataset_manifest"):
        require_path_isolated(Path(spec[field]), replay_roots, error_message="应用沙箱与训练、验证或宿主配置重叠")
    require_path_isolated(validation, replay_roots, error_message="应用沙箱与验证快照目录重叠")
    if recursive_paths_overlap(experiment, raw):
        raise ValueError("实际清洗目录与输入重叠")
    source, _, digest = _prepare_frozen_experiment(
        validation_experiment=validation, experiment=experiment, frozen_snapshot=frozen, require_train_reference=False,
    )
    pending = host / ".pending_result"
    delivery = host / "test_result_package"
    manifest = dict(schema_version=1, mode="live_apply", validation_experiment=str(validation),
                    test_raw=spec["test_raw"], frozen_snapshot_sha256=digest, spec_sha256=proof["spec_sha256"])
    _atomic_json(host / "run_manifest.json", manifest)
    report = dict(mode="live_apply", status="REPLAY_FAILED", phase="test_replay", scored=False, score=None,
                  frozen_snapshot_sha256=digest, test_execution_count=0, result_package=None)
    try:
        if digest != proof.get("frozen_snapshot_sha256"):
            raise ValueError("冻结快照指纹已改变")
        _atomic_json(host / "test_started.json", dict(started_at_unix=time.time(), frozen_snapshot_sha256=digest))
        report["test_execution_count"] = 1
        replay = await replay_runner(ReplayRequest(
            phase="live_apply", frozen_snapshot=frozen, raw_root=Path(spec["test_raw"]), train_reference=None,
            runtime_root=host / "replay_runtime", retained_result_root=pending, timeout_seconds=6 * 3600,
        ))
        report["replay_status"] = replay.status
        _verify_frozen_unchanged(source, frozen, digest)
        if replay.status != "SUCCESS" or replay.result_root != pending:
            return False
        report["phase"] = "structure_check"
        count, size = check_output(pending, spec["tables"])
        pending.rename(delivery)
        report.update(status="SUCCESS", phase="complete", result_package=str(delivery),
                      output_file_count=count, output_bytes=size, schema_checked=True)
        return True
    except asyncio.CancelledError:
        report["status"] = "INTERRUPTED"
        raise
    finally:
        if pending.exists():
            shutil.rmtree(pending)
        _atomic_json(host / "run_report.json", report)


async def run(args):
    spec_path = args.spec.expanduser().resolve(strict=True)
    spec = json.loads(spec_path.read_text(encoding="utf-8"))
    validation = args.validation_experiment.expanduser().resolve()
    if args.stage == "validate":
        failures = [entry for entry in datasets.check_inputs(spec) if not entry["ok"]]
        if failures:
            for entry in failures:
                print(f"{entry['label']} · {entry['path']}", file=sys.stderr)
            return 1
        check_inputs(spec, validation, spec_path)
        task = validate(spec, validation)
    else:
        if args.test_experiment is None:
            raise ValueError("应用阶段需要交付实验目录")
        experiment = args.test_experiment.expanduser().resolve()
        require_path_isolated(spec_path, (experiment, Path(spec["test_raw"])), error_message="应用沙箱与登记配置重叠")
        task = apply(spec, validation, experiment)
    success, received = await run_with_terminal_signals(task)
    report_root = validation if args.stage == "validate" else experiment
    print(json.dumps({"stage": args.stage, "success": success, "report": str(report_root / "host/run_report.json")}, ensure_ascii=False))
    return 128 + int(received) if received else (0 if success else 1)
