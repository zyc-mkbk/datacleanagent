from __future__ import annotations

import asyncio
import json
import sys
from dataclasses import replace
from pathlib import Path

import pytest

from agent.full_experiment import (
    FullExperiment,
    FullExperimentConfig,
)
from agent.harness import HarnessResult, ValidationHarnessConfig
from agent.test_harness import TestHarnessResult


def _full_config(tmp_path: Path) -> FullExperimentConfig:
    validation = ValidationHarnessConfig(
        project_root=Path(__file__).parents[1],
        experiment_dir=tmp_path / "validation_experiment",
        train_raw=tmp_path / "train/raw",
        train_reference=tmp_path / "train/reference",
        validation_raw=tmp_path / "validation/raw",
        validation_gold=tmp_path / "private/validation_gold",
        evaluation_manifest=tmp_path / "evaluation_manifest.json",
        dataset_manifest=tmp_path / "dataset_manifest.json",
    )
    return FullExperimentConfig(
        validation=validation,
        test_experiment=tmp_path / "test_experiment",
        test_raw=tmp_path / "test/raw",
        test_gold=tmp_path / "private/test_gold",
        evaluation_manifest=tmp_path / "evaluation_manifest.json",
    )


def _validation_result(
    tmp_path: Path,
    *,
    status: str = "SUCCESS_REPRODUCIBLE",
) -> HarnessResult:
    experiment = tmp_path / "validation_experiment"
    (experiment / "host/reproducible_snapshot").mkdir(parents=True, exist_ok=True)
    return HarnessResult(
        status=status,
        stop_reason="target_score" if status == "SUCCESS_REPRODUCIBLE" else "failed",
        rounds=3,
        repair_rounds=1,
        best_score=0.91,
        reproducible_score=0.9,
        best_snapshot=experiment / "host/best_snapshot",
        reproducible_snapshot=experiment / "host/reproducible_snapshot",
    )


def _test_result(
    tmp_path: Path,
    *,
    status: str = "SUCCESS",
    phase: str = "complete",
    score: float | None = 0.88,
) -> TestHarnessResult:
    experiment = tmp_path / "test_experiment"
    (experiment / "host/frozen_snapshot").mkdir(parents=True, exist_ok=True)
    (experiment / "host/test_result_package").mkdir(parents=True, exist_ok=True)
    return TestHarnessResult(
        status=status,
        phase=phase,
        scored=score is not None,
        score=score,
        test_execution_count=1,
        replay_status="SUCCESS" if phase != "test_replay" else status,
        frozen_snapshot_sha256="a" * 64,
        frozen_snapshot=experiment / "host/frozen_snapshot",
        result_package=experiment / "host/test_result_package",
        preflight_status="NOT_RUN",
        replay_duration_seconds=1.25,
        scoring_duration_seconds=2.5 if phase in {"scoring", "complete"} else 0.0,
    )


def _overlapping_path(
    public: Path,
    relationship: str,
    tmp_path: Path,
) -> Path:
    if relationship == "same":
        return public
    if relationship == "private_parent":
        return public.parent
    if relationship == "private_child":
        return public / "private"
    public.mkdir(parents=True, exist_ok=True)
    link = tmp_path / "private-link"
    link.symlink_to(public, target_is_directory=True)
    return link


def _assert_topology_rejected(config: FullExperimentConfig) -> None:
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        raise AssertionError("Validation must not start")

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        raise AssertionError("Test must not start")

    experiment = FullExperiment(
        config,
        validation_runner=run_validation,
        test_runner=run_test,
    )
    with pytest.raises(ValueError) as exc_info:
        asyncio.run(experiment.run("prompt"))

    assert calls == []
    assert str(exc_info.value) == "unsafe full experiment role topology"
    assert str(config.validation.validation_gold.resolve(strict=False)) not in str(
        exc_info.value,
    )
    assert str(config.test_gold.resolve(strict=False)) not in str(exc_info.value)
    assert not experiment.report_path.exists()
    assert not (config.validation.experiment_dir / "host").exists()
    assert not (config.test_experiment / "host").exists()
    assert not (config.test_experiment / "host/test_started.json").exists()


def test_validation_success_automatically_runs_test_once(tmp_path: Path) -> None:
    calls: list[str] = []
    validation_result = _validation_result(tmp_path)
    test_result = _test_result(tmp_path)

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        return validation_result

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        return test_result

    result = asyncio.run(
        FullExperiment(
            _full_config(tmp_path),
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert calls == ["validation", "test"]
    assert result.status == "SUCCESS"
    assert result.phase == "complete"
    assert result.validation_result is validation_result
    assert result.test_result is test_result


@pytest.mark.parametrize(
    ("status", "expected_status", "expected_error_code"),
    [
        ("INTERRUPTED", "INTERRUPTED", "VALIDATION_CANCELLED"),
        ("FAILED", "VALIDATION_FAILED", ""),
        ("REPLAY_FAILED", "VALIDATION_FAILED", ""),
    ],
)
def test_validation_non_success_never_starts_test(
    tmp_path: Path,
    status: str,
    expected_status: str,
    expected_error_code: str,
) -> None:
    test_calls = 0
    config = _full_config(tmp_path)

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path, status=status)

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        raise AssertionError("Test must not start")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert result.status == expected_status
    assert result.phase == "validation"
    assert result.test_result is None
    assert test_calls == 0
    assert not config.test_experiment.exists()
    assert result.report_path.is_file()
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["status"] == expected_status
    assert report["error_code"] == expected_error_code
    assert report["test"] is None
    assert report["test_execution_count"] == 0
    assert report["scoring_execution_count"] == 0


@pytest.mark.parametrize(
    "public_path",
    [
        "train_raw",
        "train_reference",
        "validation_raw",
        "experiment_dir",
        "skill_dir",
        "project_agent",
        "project_lib",
        "test_raw",
        "test_experiment",
    ],
)
@pytest.mark.parametrize("relationship", ["same", "gold_parent", "gold_child", "symlink"])
def test_test_gold_overlap_stops_full_experiment_before_validation(
    tmp_path: Path,
    public_path: str,
    relationship: str,
) -> None:
    config = _full_config(tmp_path)
    skill_dir = tmp_path / "skills/one"
    validation = replace(config.validation, skill_dirs=(skill_dir,))
    config = replace(config, validation=validation)
    candidates = {
        "train_raw": validation.train_raw,
        "train_reference": validation.train_reference,
        "validation_raw": validation.validation_raw,
        "experiment_dir": validation.experiment_dir,
        "skill_dir": skill_dir,
        "project_agent": validation.project_root / "agent",
        "project_lib": validation.project_root / "lib",
        "test_raw": config.test_raw,
        "test_experiment": config.test_experiment,
    }
    public = candidates[public_path]
    if relationship == "same":
        test_gold = public
    elif relationship == "gold_parent":
        test_gold = public.parent
    elif relationship == "gold_child":
        test_gold = public / "private_gold"
    else:
        public.mkdir(parents=True, exist_ok=True)
        link = tmp_path / "test_gold_link"
        link.symlink_to(public, target_is_directory=True)
        test_gold = link
    config = replace(config, test_gold=test_gold)
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        raise AssertionError("Validation must not start")

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        raise AssertionError("Test must not start")

    experiment = FullExperiment(
        config,
        validation_runner=run_validation,
        test_runner=run_test,
    )
    with pytest.raises(ValueError) as exc_info:
        asyncio.run(experiment.run("prompt"))

    assert calls == []
    assert str(exc_info.value) == "unsafe Test Gold path overlap"
    assert str(test_gold.expanduser().resolve(strict=False)) not in str(exc_info.value)
    assert not experiment.report_path.exists()
    assert not (config.validation.experiment_dir / "host").exists()
    assert not (config.test_experiment / "host").exists()
    assert not (config.test_experiment / "host/test_started.json").exists()


@pytest.mark.parametrize(
    "sandbox_root",
    [
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path("/System"),
        Path("/usr"),
        Path("/bin"),
        Path("/sbin"),
        Path("/private/etc"),
        Path("/private/var/select"),
    ],
)
def test_system_sandbox_root_overlap_stops_full_experiment_before_validation(
    tmp_path: Path,
    sandbox_root: Path,
) -> None:
    config = replace(
        _full_config(tmp_path),
        test_gold=sandbox_root / "private-test-gold",
    )
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        raise AssertionError("Validation must not start")

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        raise AssertionError("Test must not start")

    experiment = FullExperiment(
        config,
        validation_runner=run_validation,
        test_runner=run_test,
    )
    with pytest.raises(ValueError) as exc_info:
        asyncio.run(experiment.run("prompt"))

    assert calls == []
    assert str(exc_info.value) == "unsafe Test Gold path overlap"
    assert str(config.test_gold.resolve(strict=False)) not in str(exc_info.value)
    assert not experiment.report_path.exists()
    assert not (config.validation.experiment_dir / "host").exists()
    assert not (config.test_experiment / "host").exists()


@pytest.mark.parametrize("filename", ["config_loader.py", "model_config.yaml"])
def test_full_guard_rejects_exact_validation_worker_literal_file(
    tmp_path: Path,
    filename: str,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    config = replace(
        config,
        validation=replace(config.validation, project_root=project),
        test_gold=project / filename,
    )
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        raise AssertionError("Validation must not start")

    experiment = FullExperiment(config, validation_runner=run_validation)
    with pytest.raises(ValueError, match="^unsafe Test Gold path overlap$"):
        asyncio.run(experiment.run("prompt"))

    assert calls == []
    assert not experiment.report_path.exists()


@pytest.mark.parametrize(
    "relative_gold",
    [Path("private/test_gold"), Path("workflow/private/test_gold")],
)
def test_project_private_gold_is_not_rejected_by_full_guard(
    tmp_path: Path,
    relative_gold: Path,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    config = replace(
        config,
        validation=replace(config.validation, project_root=project),
        test_gold=project / relative_gold,
    )
    calls: list[str] = []
    validation_result = _validation_result(tmp_path)
    test_result = _test_result(tmp_path)

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        return validation_result

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        return test_result

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert calls == ["validation", "test"]
    assert result.status == "SUCCESS"


@pytest.mark.parametrize(
    "relationship",
    ["same", "private_parent", "private_child", "symlink"],
)
def test_validation_and_test_gold_must_be_disjoint(
    tmp_path: Path,
    relationship: str,
) -> None:
    config = _full_config(tmp_path)
    test_gold = _overlapping_path(
        config.validation.validation_gold,
        relationship,
        tmp_path,
    )

    _assert_topology_rejected(replace(config, test_gold=test_gold))


@pytest.mark.parametrize("public_name", ["train_raw", "train_reference", "validation_raw"])
@pytest.mark.parametrize(
    "relationship",
    ["same", "private_parent", "private_child", "symlink"],
)
def test_test_raw_must_be_disjoint_from_validation_visible_data(
    tmp_path: Path,
    public_name: str,
    relationship: str,
) -> None:
    config = _full_config(tmp_path)
    public = getattr(config.validation, public_name)
    test_raw = _overlapping_path(public, relationship, tmp_path)

    _assert_topology_rejected(replace(config, test_raw=test_raw))


@pytest.mark.parametrize(
    "public_name",
    [
        "project_agent",
        "project_lib",
        "experiment_dir",
        "skill_dir",
        "python_root",
        "system_root",
        "shell_root",
    ],
)
@pytest.mark.parametrize(
    "relationship",
    ["same", "private_parent", "private_child", "symlink"],
)
def test_test_raw_must_be_disjoint_from_validation_agent_recursive_roots(
    tmp_path: Path,
    public_name: str,
    relationship: str,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    skill_dir = tmp_path / "skills/one"
    private_root = Path("/nonexistent-dca-topology-private")
    visible_data_root = Path("/nonexistent-dca-topology-visible")
    validation = replace(
        config.validation,
        project_root=project,
        experiment_dir=tmp_path / "validation_experiment_root/experiment",
        train_raw=visible_data_root / "train/raw",
        train_reference=visible_data_root / "train/reference",
        validation_raw=visible_data_root / "validation/raw",
        skill_dirs=(skill_dir,),
        validation_gold=private_root / "validation_gold",
    )
    config = replace(config, test_gold=private_root / "test_gold")
    candidates = {
        "project_agent": project / "agent",
        "project_lib": project / "lib",
        "experiment_dir": validation.experiment_dir,
        "skill_dir": skill_dir,
        "python_root": Path(sys.prefix),
        "system_root": Path("/usr/bin"),
        "shell_root": Path("/private/var/select"),
    }
    test_raw = _overlapping_path(
        candidates[public_name],
        relationship,
        tmp_path,
    )

    _assert_topology_rejected(
        replace(config, validation=validation, test_raw=test_raw),
    )


@pytest.mark.parametrize(
    "literal_name",
    ["project_root", "config_loader", "model_config", "executable", "devnull"],
)
def test_test_raw_rejects_exact_validation_agent_literal_paths(
    tmp_path: Path,
    literal_name: str,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    validation = replace(config.validation, project_root=project)
    literals = {
        "project_root": project,
        "config_loader": project / "config_loader.py",
        "model_config": project / "model_config.yaml",
        "executable": Path(sys.executable),
        "devnull": Path("/dev/null"),
    }

    _assert_topology_rejected(
        replace(
            config,
            validation=validation,
            test_raw=literals[literal_name],
        ),
    )


@pytest.mark.parametrize(
    "relative_test_raw",
    [Path("private/test_raw"), Path("workflow/private/test_raw")],
)
def test_project_private_test_raw_is_not_rejected(
    tmp_path: Path,
    relative_test_raw: Path,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    validation = replace(config.validation, project_root=project)
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        return _test_result(tmp_path)

    result = asyncio.run(
        FullExperiment(
            replace(
                config,
                validation=validation,
                test_raw=project / relative_test_raw,
            ),
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert calls == ["validation", "test"]
    assert result.status == "SUCCESS"


def test_test_raw_may_overlap_test_experiment(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        return _test_result(tmp_path)

    result = asyncio.run(
        FullExperiment(
            replace(config, test_raw=config.test_experiment),
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert calls == ["validation", "test"]
    assert result.status == "SUCCESS"


@pytest.mark.parametrize(
    "public_name",
    [
        "train_raw",
        "train_reference",
        "validation_raw",
        "experiment_dir",
        "skill_dir",
        "project_agent",
        "project_lib",
    ],
)
@pytest.mark.parametrize(
    "relationship",
    ["same", "private_parent", "private_child", "symlink"],
)
def test_validation_gold_must_be_disjoint_from_agent_recursive_roots(
    tmp_path: Path,
    public_name: str,
    relationship: str,
) -> None:
    config = _full_config(tmp_path)
    skill_dir = tmp_path / "skills/one"
    validation = replace(config.validation, skill_dirs=(skill_dir,))
    candidates = {
        "train_raw": validation.train_raw,
        "train_reference": validation.train_reference,
        "validation_raw": validation.validation_raw,
        "experiment_dir": validation.experiment_dir,
        "skill_dir": skill_dir,
        "project_agent": validation.project_root / "agent",
        "project_lib": validation.project_root / "lib",
    }
    validation_gold = _overlapping_path(
        candidates[public_name],
        relationship,
        tmp_path,
    )

    _assert_topology_rejected(
        replace(config, validation=replace(validation, validation_gold=validation_gold)),
    )


@pytest.mark.parametrize("public_name", ["test_raw", "test_experiment"])
@pytest.mark.parametrize(
    "relationship",
    ["same", "private_parent", "private_child", "symlink"],
)
def test_validation_gold_must_be_disjoint_from_test_replay_roots(
    tmp_path: Path,
    public_name: str,
    relationship: str,
) -> None:
    config = _full_config(tmp_path)
    if public_name == "test_raw":
        config = replace(config, test_raw=tmp_path / "test_raw_root/raw")
    else:
        config = replace(
            config,
            test_experiment=tmp_path / "test_experiment_root/experiment",
        )
    validation_gold = _overlapping_path(
        getattr(config, public_name),
        relationship,
        tmp_path,
    )

    _assert_topology_rejected(
        replace(
            config,
            validation=replace(
                config.validation,
                validation_gold=validation_gold,
            ),
        ),
    )


@pytest.mark.parametrize(
    "sandbox_root",
    [
        Path(sys.prefix),
        Path(sys.base_prefix),
        Path("/System"),
        Path("/usr"),
        Path("/bin"),
        Path("/sbin"),
        Path("/private/etc"),
        Path("/private/var/select"),
    ],
)
def test_validation_gold_must_be_disjoint_from_system_recursive_roots(
    tmp_path: Path,
    sandbox_root: Path,
) -> None:
    config = _full_config(tmp_path)
    validation = replace(
        config.validation,
        validation_gold=sandbox_root / "private-validation-gold",
    )

    _assert_topology_rejected(replace(config, validation=validation))


@pytest.mark.parametrize(
    "literal_name",
    ["project_root", "config_loader", "model_config", "executable", "devnull"],
)
def test_validation_gold_rejects_exact_agent_literal_paths(
    tmp_path: Path,
    literal_name: str,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    validation = replace(config.validation, project_root=project)
    literals = {
        "project_root": project,
        "config_loader": project / "config_loader.py",
        "model_config": project / "model_config.yaml",
        "executable": Path(sys.executable),
        "devnull": Path("/dev/null"),
    }
    validation = replace(validation, validation_gold=literals[literal_name])

    _assert_topology_rejected(replace(config, validation=validation))


@pytest.mark.parametrize(
    "relative_gold",
    [Path("private/validation_gold"), Path("workflow/private/validation_gold")],
)
def test_project_private_validation_gold_is_not_rejected(
    tmp_path: Path,
    relative_gold: Path,
) -> None:
    config = _full_config(tmp_path)
    project = tmp_path / "project"
    validation = replace(
        config.validation,
        project_root=project,
        validation_gold=project / relative_gold,
    )
    calls: list[str] = []

    async def run_validation(_prompt: str) -> HarnessResult:
        calls.append("validation")
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        calls.append("test")
        return _test_result(tmp_path)

    result = asyncio.run(
        FullExperiment(
            replace(config, validation=validation),
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert calls == ["validation", "test"]
    assert result.status == "SUCCESS"


@pytest.mark.parametrize(
    ("status", "phase", "expected_scoring_count"),
    [
        ("REPLAY_FAILED", "test_replay", 0),
        ("SCORING_FAILED", "scoring", 1),
        ("INTERRUPTED", "test_replay", 0),
        ("INTERRUPTED", "scoring", 1),
    ],
)
def test_test_failure_status_is_terminal_without_retry(
    tmp_path: Path,
    status: str,
    phase: str,
    expected_scoring_count: int,
) -> None:
    test_calls = 0

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        return _test_result(tmp_path, status=status, phase=phase, score=None)

    result = asyncio.run(
        FullExperiment(
            _full_config(tmp_path),
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    assert result.status == status
    assert result.phase == phase
    assert result.test_result is not None
    assert test_calls == 1
    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["test_execution_count"] == 1
    assert report["scoring_execution_count"] == expected_scoring_count


def test_combined_report_is_host_only_complete_and_gold_free(tmp_path: Path) -> None:
    config = _full_config(tmp_path)

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        return _test_result(tmp_path)

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    expected_path = config.validation.experiment_dir / "host/full_experiment_report.json"
    assert result.report_path == expected_path.resolve()
    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["status"] == "SUCCESS"
    assert report["phase"] == "complete"
    assert report["error_code"] == ""
    assert report["validation"]["status"] == "SUCCESS_REPRODUCIBLE"
    assert report["validation"]["rounds"] == 3
    assert report["validation"]["best_score"] == 0.91
    assert report["validation"]["reproducible_score"] == 0.9
    assert report["test"]["status"] == "SUCCESS"
    assert report["test"]["phase"] == "complete"
    assert report["test"]["replay_status"] == "SUCCESS"
    assert report["test"]["score"] == 0.88
    assert report["test_execution_count"] == 1
    assert report["scoring_execution_count"] == 1
    assert report["test"]["frozen_snapshot_sha256"] == "a" * 64
    assert report["validation"]["reproducible_snapshot"] == str(
        result.validation_result.reproducible_snapshot,
    )
    assert report["test"]["frozen_snapshot"] == str(result.test_result.frozen_snapshot)
    assert report["test"]["result_package"] == str(result.test_result.result_package)
    assert report["validation_duration_seconds"] >= 0.0
    assert report["test_duration_seconds"] >= 0.0
    assert report["duration_seconds"] >= 0.0
    assert report["test"]["replay_duration_seconds"] == 1.25
    assert report["test"]["scoring_duration_seconds"] == 2.5
    assert str(config.validation.validation_gold.resolve()) not in report_text
    assert str(config.test_gold.resolve()) not in report_text
    assert "GOLD_VALUE_MUST_NOT_LEAK" not in report_text


def test_combined_report_rejects_injected_gold_paths_and_redacts_free_text(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"
    validation_gold = config.validation.validation_gold.resolve()
    test_gold = config.test_gold.resolve()
    validation_result = replace(
        _validation_result(tmp_path),
        stop_reason=f"blocked by {validation_gold}",
        best_snapshot=validation_gold / sentinel / "best_snapshot",
        reproducible_snapshot=validation_gold / sentinel / "reproducible_snapshot",
    )
    test_result = replace(
        _test_result(
            tmp_path,
            status="REPLAY_FAILED",
            phase="test_replay",
            score=None,
        ),
        replay_status=f"failed near {test_gold}",
        frozen_snapshot=test_gold / sentinel / "frozen_snapshot",
        result_package=test_gold / sentinel / "test_result_package",
    )

    async def run_validation(_prompt: str) -> HarnessResult:
        return validation_result

    async def run_test() -> TestHarnessResult:
        return test_result

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert result.status == "REPLAY_FAILED"
    assert result.report_path.is_file()
    assert report["validation"]["reproducible_snapshot"] == ""
    assert report["test"]["frozen_snapshot"] == ""
    assert report["test"]["result_package"] == ""
    assert "stop_reason" not in report["validation"]
    assert report["test"]["replay_status"] == "UNKNOWN"
    assert str(validation_gold) not in report_text
    assert str(test_gold) not in report_text
    assert sentinel not in report_text


def test_combined_report_constrains_untrusted_test_text_fields(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"
    validation_result = replace(
        _validation_result(tmp_path),
        stop_reason=sentinel,
    )
    test_result = replace(
        _test_result(tmp_path, score=None),
        status=f"FAILED_{sentinel}",
        phase=f"phase_{sentinel}",
        replay_status=sentinel,
        frozen_snapshot_sha256=sentinel,
    )

    async def run_validation(_prompt: str) -> HarnessResult:
        return validation_result

    async def run_test() -> TestHarnessResult:
        return test_result

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert result.status == "UNKNOWN"
    assert result.phase == "unknown"
    assert "stop_reason" not in report["validation"]
    assert report["status"] == "UNKNOWN"
    assert report["phase"] == "unknown"
    assert report["test"]["status"] == "UNKNOWN"
    assert report["test"]["phase"] == "unknown"
    assert report["test"]["replay_status"] == "UNKNOWN"
    assert report["test"]["frozen_snapshot_sha256"] == ""
    assert sentinel not in report_text


def test_validation_exception_writes_fixed_failure_without_starting_test(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"
    test_calls = 0

    async def run_validation(_prompt: str) -> HarnessResult:
        raise RuntimeError(
            f"{sentinel} {config.validation.validation_gold.resolve()} "
            f"{config.test_gold.resolve()}",
        )

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        raise AssertionError("Test must not start")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert test_calls == 0
    assert result.status == report["status"] == "VALIDATION_FAILED"
    assert result.phase == report["phase"] == "validation"
    assert report["error_code"] == "VALIDATION_EXCEPTION"
    assert report["validation"]["reproducible_snapshot"] == ""
    assert sentinel not in report_text
    assert str(config.validation.validation_gold.resolve()) not in report_text
    assert str(config.test_gold.resolve()) not in report_text


def test_validation_cancellation_writes_fixed_interrupted_report(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"
    test_calls = 0

    async def run_validation(_prompt: str) -> HarnessResult:
        raise asyncio.CancelledError(
            f"{sentinel} {config.validation.validation_gold.resolve()}",
        )

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        raise AssertionError("Test must not start")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert test_calls == 0
    assert result.status == report["status"] == "INTERRUPTED"
    assert result.phase == report["phase"] == "validation"
    assert report["error_code"] == "VALIDATION_CANCELLED"
    assert sentinel not in report_text
    assert str(config.validation.validation_gold.resolve()) not in report_text


@pytest.mark.parametrize("marker_exists", [False, True])
def test_test_exception_uses_started_marker_for_execution_count(
    tmp_path: Path,
    marker_exists: bool,
) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"
    test_calls = 0
    marker = config.test_experiment / "host/test_started.json"
    if marker_exists:
        marker.parent.mkdir(parents=True)
        marker.write_text(
            json.dumps(
                {
                    "schema_version": 1,
                    "frozen_snapshot_sha256": "b" * 64,
                    "started_at_unix": 1.0,
                },
            ),
            encoding="utf-8",
        )

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        raise RuntimeError(f"{sentinel} {config.test_gold.resolve()}")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert test_calls == 1
    assert result.status == report["status"] == "REPLAY_FAILED"
    assert result.phase == report["phase"] == "test_replay"
    assert report["error_code"] == "TEST_EXCEPTION"
    assert report["test_execution_count"] == int(marker_exists)
    assert result.test_result is not None
    assert result.test_result.test_execution_count == int(marker_exists)
    assert report["test"]["replay_status"] == "EXECUTION_FAILED"
    assert report["test"]["frozen_snapshot_sha256"] == (
        "b" * 64 if marker_exists else ""
    )
    assert report["test"]["frozen_snapshot"] == ""
    assert report["test"]["result_package"] == ""
    assert sentinel not in report_text
    assert str(config.test_gold.resolve()) not in report_text


def test_test_cancellation_writes_fixed_interrupted_report_without_retry(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"
    test_calls = 0

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        raise asyncio.CancelledError(f"{sentinel} {config.test_gold.resolve()}")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert test_calls == 1
    assert result.status == report["status"] == "INTERRUPTED"
    assert result.phase == report["phase"] == "test_replay"
    assert report["error_code"] == "TEST_CANCELLED"
    assert report["test_execution_count"] == 0
    assert report["test"]["replay_status"] == "INTERRUPTED"
    assert sentinel not in report_text
    assert str(config.test_gold.resolve()) not in report_text


@pytest.mark.parametrize("cancelled", [False, True])
def test_test_failure_after_scoring_marker_recovers_scoring_phase(
    tmp_path: Path,
    cancelled: bool,
) -> None:
    config = _full_config(tmp_path)
    frozen_hash = "c" * 64
    test_calls = 0

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        nonlocal test_calls
        test_calls += 1
        host = config.test_experiment / "host"
        host.mkdir(parents=True)
        marker = {
            "schema_version": 1,
            "frozen_snapshot_sha256": frozen_hash,
            "started_at_unix": 1.0,
        }
        (host / "test_started.json").write_text(
            json.dumps(marker),
            encoding="utf-8",
        )
        (host / "scoring_started.json").write_text(
            json.dumps(marker),
            encoding="utf-8",
        )
        if cancelled:
            raise asyncio.CancelledError("GOLD_VALUE_MUST_NOT_LEAK")
        raise RuntimeError("GOLD_VALUE_MUST_NOT_LEAK")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    expected_status = "INTERRUPTED" if cancelled else "SCORING_FAILED"
    expected_error = "TEST_CANCELLED" if cancelled else "TEST_EXCEPTION"
    assert test_calls == 1
    assert result.status == report["status"] == expected_status
    assert result.phase == report["phase"] == "scoring"
    assert report["error_code"] == expected_error
    assert report["test_execution_count"] == 1
    assert report["scoring_execution_count"] == 1
    assert report["test"]["frozen_snapshot_sha256"] == frozen_hash
    assert report["test"]["replay_status"] == "SUCCESS"
    assert report["test"]["frozen_snapshot"] == ""
    assert report["test"]["result_package"] == ""
    assert "GOLD_VALUE_MUST_NOT_LEAK" not in report_text


def test_conflicting_valid_start_marker_hashes_do_not_publish_either_hash(
    tmp_path: Path,
) -> None:
    config = _full_config(tmp_path)

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        host = config.test_experiment / "host"
        host.mkdir(parents=True)
        for name, frozen_hash in (
            ("test_started.json", "b" * 64),
            ("scoring_started.json", "c" * 64),
        ):
            (host / name).write_text(
                json.dumps(
                    {
                        "schema_version": 1,
                        "frozen_snapshot_sha256": frozen_hash,
                        "started_at_unix": 1.0,
                    },
                ),
                encoding="utf-8",
            )
        raise RuntimeError("failed after scoring started")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert result.status == report["status"] == "SCORING_FAILED"
    assert result.phase == report["phase"] == "scoring"
    assert report["test_execution_count"] == 1
    assert report["scoring_execution_count"] == 1
    assert report["test"]["replay_status"] == "SUCCESS"
    assert report["test"]["frozen_snapshot_sha256"] == ""


@pytest.mark.parametrize(
    "marker_text",
    [
        "{",
        json.dumps({"schema_version": True, "frozen_snapshot_sha256": "d" * 64}),
        json.dumps({"schema_version": 2, "frozen_snapshot_sha256": "d" * 64}),
        json.dumps({"schema_version": 1, "frozen_snapshot_sha256": "invalid"}),
    ],
)
def test_test_exception_ignores_invalid_start_markers(
    tmp_path: Path,
    marker_text: str,
) -> None:
    config = _full_config(tmp_path)

    async def run_validation(_prompt: str) -> HarnessResult:
        return _validation_result(tmp_path)

    async def run_test() -> TestHarnessResult:
        host = config.test_experiment / "host"
        host.mkdir(parents=True)
        (host / "test_started.json").write_text(marker_text, encoding="utf-8")
        (host / "scoring_started.json").write_text(marker_text, encoding="utf-8")
        raise RuntimeError("failed")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert result.status == "REPLAY_FAILED"
    assert result.phase == "test_replay"
    assert report["test_execution_count"] == 0
    assert report["scoring_execution_count"] == 0
    assert report["test"]["frozen_snapshot_sha256"] == ""


def test_public_paths_are_serialized_in_resolved_form(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    validation_result = replace(
        _validation_result(tmp_path),
        reproducible_snapshot=(
            config.validation.experiment_dir
            / "host/temporary/../reproducible_snapshot"
        ),
    )
    test_result = replace(
        _test_result(tmp_path),
        frozen_snapshot=config.test_experiment / "host/temporary/../frozen_snapshot",
        result_package=config.test_experiment / "host/temporary/../test_result_package",
    )

    async def run_validation(_prompt: str) -> HarnessResult:
        return validation_result

    async def run_test() -> TestHarnessResult:
        return test_result

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["validation"]["reproducible_snapshot"] == str(
        validation_result.reproducible_snapshot.resolve(),
    )
    assert report["test"]["frozen_snapshot"] == str(
        test_result.frozen_snapshot.resolve(),
    )
    assert report["test"]["result_package"] == str(
        test_result.result_package.resolve(),
    )


def test_public_paths_omit_artifacts_that_do_not_exist(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    validation_result = replace(
        _validation_result(tmp_path),
        reproducible_snapshot=(
            config.validation.experiment_dir / "host/missing_reproducible_snapshot"
        ),
    )
    test_result = replace(
        _test_result(tmp_path),
        frozen_snapshot=config.test_experiment / "host/missing_frozen_snapshot",
        result_package=config.test_experiment / "host/missing_test_result_package",
    )

    async def run_validation(_prompt: str) -> HarnessResult:
        return validation_result

    async def run_test() -> TestHarnessResult:
        return test_result

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report = json.loads(result.report_path.read_text(encoding="utf-8"))
    assert report["validation"]["reproducible_snapshot"] == ""
    assert report["test"]["frozen_snapshot"] == ""
    assert report["test"]["result_package"] == ""


def test_combined_report_constrains_unknown_validation_status(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    sentinel = "GOLD_VALUE_MUST_NOT_LEAK"

    async def run_validation(_prompt: str) -> HarnessResult:
        return replace(
            _validation_result(tmp_path),
            status=sentinel,
            stop_reason=sentinel,
        )

    async def run_test() -> TestHarnessResult:
        raise AssertionError("Test must not start")

    result = asyncio.run(
        FullExperiment(
            config,
            validation_runner=run_validation,
            test_runner=run_test,
        ).run("prompt"),
    )

    report_text = result.report_path.read_text(encoding="utf-8")
    report = json.loads(report_text)
    assert report["validation"]["status"] == "UNKNOWN"
    assert "stop_reason" not in report["validation"]
    assert sentinel not in report_text


def test_default_runners_reuse_existing_harnesses_without_preflight(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import agent.full_experiment as module

    config = _full_config(tmp_path)
    validation_result = _validation_result(tmp_path)
    test_result = _test_result(tmp_path)
    seen: dict[str, object] = {}

    class FakeValidationHarness:
        def __init__(self, validation_config: ValidationHarnessConfig) -> None:
            seen["validation_config"] = validation_config

        async def run(self, prompt: str) -> HarnessResult:
            seen["prompt"] = prompt
            return validation_result

    class FakeTestHarness:
        def __init__(self, test_config: object) -> None:
            seen["test_config"] = test_config

        async def run(self) -> TestHarnessResult:
            return test_result

    monkeypatch.setattr(module, "ValidationHarness", FakeValidationHarness)
    monkeypatch.setattr(module, "TestHarness", FakeTestHarness)

    result = asyncio.run(FullExperiment(config).run("default prompt"))

    assert result.status == "SUCCESS"
    assert seen["validation_config"] is config.validation
    validation_config = seen["validation_config"]
    for test_only_field in ("test_experiment", "test_raw", "test_gold"):
        assert not hasattr(validation_config, test_only_field)
    assert seen["prompt"] == "default prompt"
    test_config = seen["test_config"]
    assert test_config.validation_experiment == config.validation.experiment_dir
    assert test_config.preflight_attestation is None
    assert test_config.test_experiment == config.test_experiment
    assert test_config.test_raw == config.test_raw
    assert test_config.test_gold == config.test_gold
    assert test_config.evaluation_manifest == config.evaluation_manifest
    assert test_config.replay_timeout_seconds == config.test_replay_timeout_seconds
    assert test_config.scoring_timeout_seconds == config.test_scoring_timeout_seconds


def test_private_input_beside_raw_in_enumerable_train_root_is_rejected(tmp_path: Path) -> None:
    config = _full_config(tmp_path)
    nested = config.validation.train_raw.parent / 'private'
    _assert_topology_rejected(replace(config, test_raw=nested))
    _assert_topology_rejected(replace(config, validation=replace(config.validation, validation_gold=nested)))
