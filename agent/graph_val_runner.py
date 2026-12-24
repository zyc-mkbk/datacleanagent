"""Host-side graph detection and review during iterative Data Clean Agent validation."""
from __future__ import annotations

import asyncio
import csv
import json
import hashlib
import math
import os
import secrets
import time
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

from graph.profiles import graph_profile
from scoring.graph_val_feedback import public_graph_feedback, score_validation_cells, validate_final_inputs, validation_paths
from workflow.graph_diagnostics import compare_outputs, diagnose
from workflow.graph_evidence import EvidenceLedger
from workflow.graph_progress import PipelineSnapshot, RoundProgress, notes_metadata, round_summary
from workflow.graph_selection import Combination, Detector, Selection, alarm_changes, choose_next
from workflow.graph_standalone import check_standalone
from workflow.graph_train_check import train_feedback, train_replay_passed
from workflow.graph_val_cache import _prediction_hash

from agent.harness import _RedactingTee, _turn_metrics
from agent.harness_sandbox import require_path_isolated, sandbox_visible_recursive_roots
from agent.worker_client import JsonlWorkerClient, SandboxedWorkerConfig, build_sandboxed_worker_launch
from workflow.graph_pseudo import select_reviewed_cells, _TRACE_COLUMNS, ReviewFormatError
from workflow.graph_replay import execute_stage, load_graph_submission, snapshot_code, tree_sha256
from workflow.harness_evaluation import load_evaluation_manifest, score_equal_weight_reference_directory


@dataclass(frozen=True)
class GraphValConfig:
    project_root: Path
    experiment_dir: Path
    train_raw: Path
    train_reference: Path
    validation_raw: Path
    validation_gold: Path
    evaluation_manifest: Path
    model_bundle: Path
    source_graph_dir: Path
    source_supervision_dir: Path
    source_embedding_dir: Path
    embedding_model_dir: Path | None = None
    max_rounds: int = 20
    patience: int = 3
    target_score: float = 1.0
    max_iters: int = 10_000
    replay_timeout_seconds: float = 1800
    device: str = "cpu"
    seed: int = 666
    epochs: int = 2
    learning_rate: float = 3e-5
    batch_size: int = 64
    pseudo_weight: float = .25
    expected_initial_model_sha256: str | None = None
    source_ready_timeout_seconds: float = 0
    adaptation_enabled: bool = True
    benchmark_profile: str = ""
    graph_cache_dir: Path | None = None
    validation_clean_split: Path | None = None
    optimize_standalone: bool = True
    inference_workers: int = 0
    adaptation_workers: int = 0


class RGCNBackend:
    """The trainer receives only explicit source training assets and pseudo labels."""
    def __init__(self, config: GraphValConfig, *, embedding_backend: Any = None):
        from workflow.graph_val_cache import ValidationDetectionCache
        cohort = graph_profile(config.benchmark_profile)
        self.workers = config.inference_workers
        if type(self.workers) is not int or (self.workers and (
                self.workers != 14 or config.batch_size != 64 or config.device != "cuda"
                or not cohort or not cohort.parallel or config.graph_cache_dir is None)):
            raise ValueError("Parallel inference requires the approved N18 or I48 CUDA configuration")
        self.adaptation_workers = config.adaptation_workers
        if type(self.adaptation_workers) is not int or (self.adaptation_workers and (
                self.adaptation_workers != 4 or self.workers != 14 or not config.adaptation_enabled)):
            raise ValueError("Parallel adaptation requires the N18 or I48 GPU profile and 4 workers")
        self.target_cache = None
        if config.graph_cache_dir is not None:
            from workflow.graph_target_cache import TargetCache
            if embedding_backend is not None or config.embedding_model_dir is None:
                raise ValueError("persistent target features require a local encoder snapshot")
            self.target_cache = TargetCache(config)
        self.cache = ValidationDetectionCache(config.experiment_dir / "host", self.target_cache)
        self.source = (config.source_graph_dir, config.source_supervision_dir, config.source_embedding_dir)
        self.inference = dict(embedding_backend=embedding_backend, embedding_model_dir=config.embedding_model_dir,
                              device=config.device, seed=config.seed, batch_size=config.batch_size)
        self.training = dict(epochs=config.epochs, learning_rate=config.learning_rate, pseudo_weight=config.pseudo_weight)

    def detect(self, raw_root: Path, model_bundle: Path, output_dir: Path) -> dict[str, Any]:
        if self.workers:
            from graph.parallel_detection import run_detection
        else:
            from graph.cell_runtime import run_detection
        return self.cache.detect(run_detection, raw_dir=raw_root, model_bundle=model_bundle,
                                 output_dir=output_dir, **self.inference)

    def adapt(self, parent_bundle: Path, original_root: Path, repaired_root: Path, pseudo_cells: Path,
              output_dir: Path, *, expected_views: dict) -> dict[str, Any]:
        if self.adaptation_workers:
            from graph.parallel_adaptation import run_adaptation
        else:
            from graph.cell_adaptation import run_adaptation
        return run_adaptation(parent_bundle=parent_bundle, source_graph_dir=self.source[0],
            source_supervision_dir=self.source[1], source_embedding_dir=self.source[2],
            original_raw_dir=original_root, target_raw_dir=repaired_root, pseudo_cells=pseudo_cells, output_dir=output_dir,
            expected_views=expected_views, target_cache=self.target_cache, **self.inference, **self.training)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _publish_predictions(workdir: Path, split: str, source: Path, *, filename: str = "predictions.csv") -> None:
    if filename not in ("predictions.csv", "alarm_changes.csv"):
        raise ValueError("unknown detection file")
    if split not in ("train", "validation"):
        raise ValueError("unknown detection split")
    # Pin all directories. The worker may have replaced entries between rounds.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    work = os.open(workdir, flags)
    try:
        try:
            os.mkdir("inputs", mode=0o700, dir_fd=work)
        except FileExistsError:
            pass
        parent = os.open("inputs", flags, dir_fd=work)
        try:
            try:
                os.mkdir(split, mode=0o700, dir_fd=parent)
            except FileExistsError:
                pass
            inputs = os.open(split, flags, dir_fd=parent)
        finally:
            os.close(parent)
        try:
            temp = ".predictions-" + secrets.token_hex(16)
            fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=inputs)
            try:
                with os.fdopen(fd, "wb") as target, source.open("rb") as stream:
                    shutil.copyfileobj(stream, target)
                os.replace(temp, filename, src_dir_fd=inputs, dst_dir_fd=inputs)
            finally:
                try:
                    os.unlink(temp, dir_fd=inputs)
                except FileNotFoundError:
                    pass
        finally:
            os.close(inputs)
    finally:
        os.close(work)


def _score(report: dict[str, Any]) -> float:
    value = float(report["metrics"]["composite_score"])
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("invalid host evaluation score")
    return value


_REPLAY_ERRORS = (ValueError, RuntimeError, OSError, KeyError, csv.Error, TimeoutError)


class InvalidTrain(ValueError):
    def __init__(self, report):
        super().__init__("Train output failed structural checks")
        self.feedback = train_feedback(report)


@dataclass(frozen=True)
class Evaluation:
    pair: Combination
    train: dict
    val: dict
    review: dict

    @property
    def validation_dir(self) -> Path:
        # Each evaluation has its own validation/review/combined_predictions.csv.
        return Path(self.review["combined_predictions"]).parents[1]


class GraphValidationRunner:
    def __init__(self, config: GraphValConfig, *, worker: Any = None, backend: Any = None):
        self.config = config
        self.experiment = config.experiment_dir.expanduser().resolve()
        self.workdir = self.experiment / "agent_workdir"
        self.host = self.experiment / "host"
        self.worker = worker
        self.backend = backend or RGCNBackend(config)
        self.worker_log = None
        self._active = None
        self._checks = 0
        self._candidates: dict[str, Detector] = {}
        self.selection = Selection()
        self._progress = RoundProgress()
        self._shown_predictions: dict[str, tuple[Path, str]] = {}
        self._input_changes: dict[str, dict] = {}

    def _prepare(self, prompt: str = "") -> None:
        c = self.config
        if min(c.max_rounds, c.patience, c.max_iters, c.epochs, c.batch_size) < 1:
            raise ValueError("round, epoch and batch counts must be positive")
        if not math.isfinite(c.target_score) or not 0 <= c.target_score <= 1:
            raise ValueError("target_score must be between zero and one")
        if not all(math.isfinite(v) and v > 0 for v in (c.learning_rate, c.pseudo_weight, c.replay_timeout_seconds)):
            raise ValueError("learning rate, pseudo weight and replay timeout must be positive and finite")
        for p in (c.project_root, c.train_raw, c.train_reference, c.validation_raw, c.validation_gold, c.model_bundle,
                  c.source_graph_dir, c.source_supervision_dir):
            if not p.is_dir():
                raise ValueError(f"required input directory is missing: {p}")
        if not math.isfinite(c.source_ready_timeout_seconds) or c.source_ready_timeout_seconds < 0:
            raise ValueError("source_ready_timeout_seconds must be nonnegative and finite")
        if not c.source_embedding_dir.is_dir() and not c.source_ready_timeout_seconds:
            raise ValueError(f"required source embedding directory is missing: {c.source_embedding_dir}")
        initial_hash = _model_weight_hash(c.model_bundle)
        if c.expected_initial_model_sha256 is not None and c.expected_initial_model_sha256 != initial_hash:
            raise ValueError("initial graph weights differ from the configured experiment")
        public = sandbox_visible_recursive_roots(c.project_root / "agent", c.project_root / "lib",
                    c.train_raw, c.train_reference, c.validation_raw, c.project_root / "skills", self.workdir, include_shell_state=True)
        for private in (c.validation_gold, c.source_graph_dir, c.source_supervision_dir, c.source_embedding_dir, c.model_bundle, c.evaluation_manifest, self.host):
            require_path_isolated(private, public, error_message="private/public path overlap")
        if c.graph_cache_dir is not None:
            require_path_isolated(c.graph_cache_dir, public, error_message="graph cache must stay host-only")
        if c.validation_clean_split is not None:
            dirty, clean = validation_paths(c.validation_raw, c.validation_clean_split)
            for private in (clean, clean / "raw", clean / "keys.csv", dirty.parent / "keys.csv",
                            dirty.parent / "mimic_native_error_log.csv"):
                require_path_isolated(private, public, error_message="private Val scoring data overlaps Agent inputs")
        self.val_keys = load_evaluation_manifest(c.evaluation_manifest, c.validation_gold)
        self.train_keys = load_evaluation_manifest(c.evaluation_manifest, c.train_reference)
        if type(c.optimize_standalone) is not bool:
            raise ValueError("optimize_standalone must be a boolean")
        cohort = graph_profile(c.benchmark_profile)
        if type(c.adaptation_enabled) is not bool:
            raise ValueError("invalid adaptation flag")
        if cohort and (len(self.val_keys) != cohort.targets or self.train_keys != self.val_keys):
            raise ValueError(f"{c.benchmark_profile} requires the same {cohort.targets} target tables on Train and Val")
        if c.benchmark_profile:
            validate_final_inputs(c)
        if c.train_raw.resolve() == c.validation_raw.resolve():
            raise ValueError("Train and Val must have distinct raw roots")
        self.initial = Detector(c.model_bundle.resolve(), initial_hash)
        self._origin_hash = tree_sha256(self.initial.path)
        self._inputs = {raw: tree_sha256(raw) for raw in (c.train_raw, c.validation_raw)}
        self.experiment.mkdir(parents=True, exist_ok=False)
        self.workdir.mkdir()
        self.host.mkdir()
        self.ledger = EvidenceLedger(c.validation_raw, self.host / "evidence")
        _write(self.host / "run_manifest.json", {"schema_version": 2, "mode": "graph_adaptive_val",
            "train_raw_sha256": self._inputs[c.train_raw], "validation_raw_sha256": self._inputs[c.validation_raw],
            "evaluation_manifest_sha256": hashlib.sha256(c.evaluation_manifest.read_bytes()).hexdigest(),
            "error_metrics_scope": "final" if c.benchmark_profile else "validation_original_cells_combined",
            "target_supervision": "agent_evidence_v2", "initial_model_sha256": initial_hash,
            "train_reference": str(c.train_reference.resolve()),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "skills": {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((c.project_root / "skills").glob("*/SKILL.md"))},
            "model_switch": "compare_same_code_from_initial" if c.adaptation_enabled else "fixed", "threshold": "inherited_from_initial_model",
            "pretraining_experiment_overlap": "NOT_AUDITED",
            "configuration": {name: str(value) if isinstance(value, Path) else value for name, value in vars(c).items()}})

    def _create_worker(self) -> Any:
        from lib.agent_runtime import build_worker_model_environment
        environment = build_worker_model_environment("react_planner", "MiniMax-M3")
        _write(self.host / "worker_model.json", {"model": environment.get("MODEL_NAME")})
        launcher = build_sandboxed_worker_launch
        if sys.platform == "linux":
            from agent.graph_linux_worker import build_linux_graph_worker_launch
            launcher = build_linux_graph_worker_launch
        launch = launcher(SandboxedWorkerConfig(
            project_root=self.config.project_root, agent_workdir=self.workdir, runtime_root=self.host / "worker_runtime",
            public_read_roots=(self.config.train_raw, self.config.train_reference, self.config.validation_raw),
            skill_dirs=(self.config.project_root / "skills",), max_iters=self.config.max_iters, model_environment=environment))
        self.worker_log = (self.host / "worker.log").open("a", encoding="utf-8")
        secrets = [environment.get("OPENAI_API_KEY", "")]
        secrets.extend(json.loads(environment.get("OPENAI_API_KEYS_JSON", "[]")))
        return JsonlWorkerClient(command=launch.command, cwd=launch.cwd, env=launch.env,
            train_self_check=self._self_check, stream_limit=64 * 1024 * 1024, output=_RedactingTee((self.worker_log,), tuple(str(v) for v in secrets if v)))

    async def _pipeline(self, code: Path, raw: Path, detection: dict[str, Any], root: Path, *,
                        conversion_predictions: Path | None = None) -> tuple[Path, dict[str, Any]]:
        submission = load_graph_submission(code)
        if submission.schema_version != 2:
            raise ValueError("Adaptive Val requires schema_version=2 with explicit cell reviews")
        repaired, converted = root / "repaired", root / "result"
        predictions = Path(detection["predictions"])
        reviews = root / "agent_reviews.csv"
        await execute_stage(workdir=code, argv=submission.repair_argv, raw_root=raw, predictions=predictions,
                            output_dir=repaired, runtime_dir=root / "repair_runtime", review_path=reviews,
                            timeout_seconds=self.config.replay_timeout_seconds)
        selected = select_reviewed_cells(raw_dir=raw, repaired_dir=repaired, predictions_before=predictions,
                                         reviews_path=reviews, output_dir=root / "review", train_passed=None)
        await execute_stage(workdir=code, argv=submission.convert_argv, raw_root=repaired,
                            predictions=conversion_predictions or predictions,
                            output_dir=converted, runtime_dir=root / "convert_runtime",
                            timeout_seconds=self.config.replay_timeout_seconds)
        return converted, selected

    def _prompt(self, prompt: str, feedback: dict[str, Any]) -> str:
        contract = {
            "schema_version": 2, "code_files": ["repair.py", "convert.py"],
            "repair": {"argv": ["python", "repair.py", "--raw", "{raw_root}", "--predictions", "{predictions}", "--output", "{output_dir}"]},
            "convert": {"argv": ["python", "convert.py", "--raw", "{raw_root}", "--output", "{output_dir}"]}}
        return (prompt + "\n[Graph-adaptive Val contract]\n"
            f"Train raw: {self.config.train_raw.resolve()}\nTrain target: {self.config.train_reference.resolve()}\n"
            f"Val raw: {self.config.validation_raw.resolve()}\nAgent workdir: {self.workdir}\n"
            "Train detections: inputs/train/predictions.csv. Val detections: inputs/validation/predictions.csv. "
            "Each split also has alarm_changes.csv (table,raw_row_index,column,change). "
            "Changes compare the predictions actually shown to you on consecutive turns. First turn has no baseline. "
            f"Alarm changes: {json.dumps(self._input_changes)}. "
            "Improve the final tables every turn. Read prior pipeline_notes.md if present. "
            "Inspect the weakest and regressing tables even if alarms did not change. Check both repair.py "
            "and convert.py, including cohort filters, joins, time boundaries, field mappings and formatting. "
            "Test hypotheses on Train. Change general rules only with evidence, rerun train_self_check() "
            "and check other tables for regressions. If outputs did not change, check which rules took effect. "
            "Append a short entry to pipeline_notes.md covering losses, rules checked, edits or reasons to keep "
            "them, Train results and next checks. Aggregates only, no identifiers or samples. Keep notes out of "
            "code_files and replay. Check added and removed alarms. A changed flag is a lead, never a label. "
            "Check for a general pattern against independent raw evidence and Train examples. "
            "Encode verified patterns as reusable checks and repairs that also find unflagged cases. "
            "Keep original values when the replacement is not established. "
            "First learn on Train raw, reference and Train detections. Write graph_submission.json and declared code. "
            "Call train_self_check() to replay the current code on Train as needed before submitting. "
            "Inspect structural issues and residuals. The host rechecks the submitted version. "
            "Then apply general rules to Val raw and its own detections. Never hardcode examples or paths. "
            "Repair must preserve input file names, column order and row positions; conversion then creates the target format. "
            "The repair script must also write a CSV using os.environ['GRAPH_REVIEW_PATH'] when provided. "
            "During graph development read predictions BEFORE deciding repairs and review independent misses. "
            "Make --predictions optional in repair.py. Without it, run the same raw-data rules, still write reviews "
            "to GRAPH_REVIEW_PATH when supplied, and never load cached predictions, graph assets or a model. "
            "Conversion must run on repaired tables alone. At freeze, both stages run once on Val without graph inputs. "
            f"Exact CSV header: {','.join(_TRACE_COLUMNS)}\n"
            "Set review_version=2, rule_id to your stable rule name, trigger=alarm/rule/both. "
            "basis=match for positively verified clean, violation for an intrinsically invalid value, "
            "mismatch for a proven error by comparison, unknown for uncertain. "
            "Provide a concrete check_result. sources and repair_sources must be JSON arrays of "
            "[table,1-based row,column] triples from this raw split. Exclude the target itself and use [] "
            "for no dependencies. match/mismatch require sources. For an alarmed source, include its own "
            "independent clean review or abstain. Do not create circular supports. Provide repair_sources "
            "for a proven replacement separately from evidence that the original is wrong. "
            "Checking formatting or failing to find anomalies cannot establish clean. "
            "Use the relative table name without .csv, a 1-based original row number, and the exact CSV field strings. "
            "For each actually reviewed cell, decision is error, clean, or uncertain for the ORIGINAL value. "
            "Set repair_confirmed to 1 only for an error with an evidence-backed replacement; otherwise use 0, "
            "leave the value unchanged, and repeat its original value in repaired_value. Account for every edit. "
            "Review graph alarms, recording explicitly verified false alarms as clean. Inspect rows beyond graph "
            "alarms when rules identify additional errors. Independently examine every icu/chartevents.charttime, "
            "including graph-negative cells. Record uncertain when the available evidence is insufficient. "
            "Never label untouched cells clean by default. A header-only CSV is valid when no cells were reviewed. "
            "The host executes both stages from scratch on Train and Val, provides aggregate feedback, and checks trace integrity for training. Only official Val evidence contributes labels. "
            "Val score_components give schema, key, aligned-cell and exact-row F1 overall and per table "
            "(weights 10%, 20%, 40%, 30%). "
            + ("Final error_detection counts only explicit script error decisions. Unreviewed graph alarms do not count. "
               "Final error_repair measures substantive edits that restore the target. Both give whole-Val "
               "precision, recall and F1 for original cells in the standard deliverable fields. "
               "Numerically equal chart valuenum and inputevents amount are equivalent. "
               if self.config.benchmark_profile else
               "error_detection covers graph alarms with script reviews, error_repair covers actual changes. "
               "Both are whole-Val precision, recall and F1 on original cells. ")
            + "Null means unavailable. Use these aggregates to check general rules on Train, never probe individual labels. "
            "Use detection coordinates, never access private labels. Outputs are fresh directories supplied dynamically. "
            "The following argv is an example; scripts and all required helper/config files must be declared in code_files.\n"
            + json.dumps(contract, ensure_ascii=False) + "\n" + round_summary(feedback)
            + "\nFeedback:\n" + json.dumps(feedback, ensure_ascii=False))

    def _check_detection(self, raw: Path, detector: Detector, report: dict) -> None:
        identity = report["detection_identity"]
        path = Path(report["predictions"])
        if (detector == self.initial and tree_sha256(detector.path) != self._origin_hash):
            raise ValueError("initial detector metadata changed")
        if (not self.selection.valid(detector) or report["status"] != "SUCCESS"
                or report["model_sha256"] != detector.sha256 or _model_weight_hash(detector.path) != detector.sha256
                or identity["model_bundle_sha256"] != tree_sha256(detector.path)
                or identity["raw_root"] != str(raw.resolve()) or identity["raw_sha256"] != self._inputs[raw]
                or tree_sha256(raw) != self._inputs[raw] or self.host not in path.resolve().parents
                or _prediction_hash(path) != report["predictions_sha256"]):
            raise ValueError("mismatched graph input, detector or predictions")

    async def _detections(self, detector: Detector, root: Path, *, publish=False) -> dict[Path, dict]:
        c = self.config
        results = {}
        for raw, folder in ((c.train_raw, "train_detection"), (c.validation_raw, "detection")):
            results[raw] = await asyncio.to_thread(self.backend.detect, raw, detector.path, root / folder)
        # Finish both checks before publishing either split. Cached CSVs must
        # stay private even when the Agent edits its own copies.
        for raw, result in results.items():
            self._check_detection(raw, detector, result)
        if publish:
            await asyncio.to_thread(self._publish_inputs, root, results)
        return results

    def _publish_inputs(self, root: Path, results: dict[Path, dict]) -> None:
        # Compare host copies from actual Agent turns, never worker edits,
        # rejected candidates, self-checks or the final replay.
        shown, summary = {}, {}
        for raw, split in ((self.config.train_raw, "train"), (self.config.validation_raw, "validation")):
            current = Path(results[raw]["predictions"])
            digest = results[raw]["predictions_sha256"]
            previous = self._shown_predictions.get(split)
            delta = root / f"{split}_alarm_changes.csv"
            counts = {"added": 0, "removed": 0}
            with delta.open("x", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(("table", "raw_row_index", "column", "change"))
                if previous and previous[1] != digest:
                    if _prediction_hash(previous[0]) != previous[1]:
                        raise ValueError("previously published prediction source changed")
                    counts = alarm_changes(previous[0], current,
                                           on_change=lambda cell, change: writer.writerow((*cell, change)))
            shown[split] = (current, digest)
            summary[split] = {"has_previous": previous is not None, **counts}
        for split, (current, _) in shown.items():
            _publish_predictions(self.workdir, split, current)
            _publish_predictions(self.workdir, split, root / f"{split}_alarm_changes.csv", filename="alarm_changes.csv")
        self._shown_predictions, self._input_changes = shown, summary

    async def _train(self, code, detector, detection, root):
        c = self.config
        self._check_detection(c.train_raw, detector, detection)
        output, _ = await self._pipeline(code, c.train_raw, detection, root / "train")
        return score_equal_weight_reference_directory(output, c.train_reference, self.train_keys)

    async def _self_check(self) -> dict:
        if self._active is None:
            raise RuntimeError("no active graph turn")
        root, detector, detection = self._active
        self._checks += 1
        checks = root / "self_checks"
        checks.mkdir(exist_ok=True)
        entry = {"check": self._checks, "model_sha256": detector.sha256,
                 "train_raw_sha256": self._inputs[self.config.train_raw],
                 "predictions_sha256": detection["predictions_sha256"]}
        try:
            with TemporaryDirectory(dir=checks) as tmp:
                code = Path(tmp) / "code"
                entry["code_sha256"] = snapshot_code(self.workdir, code)
                report = await self._train(code, detector, detection, Path(tmp))
                feedback = train_feedback(report)
        except _REPLAY_ERRORS as exc:
            feedback = {"train_passed": False, "error_type": type(exc).__name__,
                        "required_action": "检查提交清单、两阶段脚本、复核表与原始坐标后重试。"}
            if isinstance(exc, ReviewFormatError):
                feedback["review_error"] = str(exc)
        _write(checks / f"check_{self._checks:04d}.json", {**entry, "result": feedback})
        return feedback

    async def _evaluate(self, index, code, detector, root, detections=None) -> Evaluation:
        c = self.config
        detections = detections or await self._detections(detector, root)
        train = await self._train(code, detector, detections[c.train_raw], root)
        _write(root / "train_score.json", train)
        if not train_replay_passed(train):
            raise InvalidTrain(train)
        detection = detections[c.validation_raw]
        self._check_detection(c.validation_raw, detector, detection)
        result, review = await self._pipeline(code, c.validation_raw, detection, root / "validation")
        val = score_equal_weight_reference_directory(result, c.validation_gold, self.val_keys)
        _write(root / "val_score.json", val)
        if not train_replay_passed(val):
            raise ValueError("invalid Val output structure")
        pair = Combination(index, detector, code, tree_sha256(code), _score(val), Path(detection["predictions"]))
        return Evaluation(pair, train, val, review)

    async def _adapt(self, evidence: dict, root: Path) -> Detector:
        c, initial = self.config, self.initial
        if (tree_sha256(initial.path) != self._origin_hash
                or tree_sha256(c.validation_raw) != self._inputs[c.validation_raw]):
            raise ValueError("training origin changed")
        versions = frozenset(evidence["label_ids"])
        if not versions or not self.selection.revoked.isdisjoint(versions):
            raise ValueError("empty or invalid evidence")
        digest = evidence["digest"]
        cached = self._candidates.get(digest)
        if cached is not None:
            if cached.labels != versions or cached.sha256 != _model_weight_hash(cached.path):
                raise ValueError("inconsistent candidate cache")
            return cached
        deadline = time.monotonic() + c.source_ready_timeout_seconds
        while not c.source_embedding_dir.is_dir():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise RuntimeError("source embeddings did not become ready")
            await asyncio.sleep(min(30, remaining))
        output = root / "adapted_model"
        result = await asyncio.to_thread(self.backend.adapt, initial.path, c.validation_raw,
            Path(evidence["repaired_root"]), Path(evidence["pseudo_cells"]), output, expected_views=evidence["views"])
        if getattr(c, "adaptation_workers", 0) and (
                result.get("sampling_workers") != c.adaptation_workers or result.get("ordered_steps") is not True):
            raise ValueError("parallel trainer settings differ from manifest")
        model = Path(result["model_bundle"]).resolve()
        if (result["status"] != "SUCCESS" or model != output / "model_bundle"
                or result["parent_model_sha256"] != initial.sha256 or _model_weight_hash(initial.path) != initial.sha256
                or result["model_sha256"] != _model_weight_hash(model) or result["model_sha256"] == initial.sha256
                or result["verified_views"] != evidence["views"] or result["pseudo_label_counts"] != evidence["counts"]
                or result["pseudo_count"] != len(versions) or result["source_training_folds"] != [0, 1, 2]
                or result["optimizer_steps"] < 1 or len(result["losses"]) != c.epochs
                or not all(math.isfinite(x) for x in result["losses"])):
            raise ValueError("candidate training provenance or optimizer output invalid")
        manifest = json.loads((model / "model_manifest.json").read_text())
        origin = json.loads((initial.path / "model_manifest.json").read_text())
        if manifest["parent_model_sha256"] != initial.sha256 or manifest["threshold"] != origin["threshold"]:
            raise ValueError("candidate parent or threshold mismatch")
        candidate = Detector(model, result["model_sha256"], versions, digest)
        _write(output / "evidence_binding.json", {"digest": digest, "label_ids": sorted(versions),
               "parent_model_sha256": initial.sha256, "model_sha256": candidate.sha256})
        self._candidates[digest] = candidate
        return candidate

    async def _compare(self, old: Evaluation, evidence: dict, root: Path, record: dict) -> Evaluation:
        selection = self.selection
        selection.withdraw(evidence["revoked_ids"])
        record.update(pseudo_count=len(evidence["label_ids"]), pseudo_label_counts=evidence["counts"],
                      evidence_audit=evidence["audit"], evidence_digest=evidence["digest"],
                      revoked_count=len(evidence["revoked_ids"]), training_origin_sha256=self.initial.sha256)
        if not selection.valid(old.pair.detector):
            # Never compare a candidate against revoked weights, even if they
            # just achieved the highest score. Re-score the identical code.
            record["withdrawn_model_sha256"] = old.pair.detector.sha256
            old = await self._evaluate(old.pair.index, old.pair.code, self.initial, root / "fallback")
        current = old.pair
        record.update(before_score=current.score, comparison_model_sha256=current.detector.sha256,
                      candidate_adopted=False, candidate_improved=False, optimizer_steps=0,
                      fit_executed=False, weights_changed_from_initial=False, training_seconds=0.0)
        status = "DISABLED"
        new = None
        if self.config.adaptation_enabled:
            if not evidence["label_ids"]:
                status = "SKIPPED_NO_PSEUDO"
            elif current.detector.digest == evidence["digest"]:
                status = "UNCHANGED"
            else:
                try:
                    reused = evidence["digest"] in self._candidates
                    started = time.monotonic()
                    detector = await self._adapt(evidence, root)
                    record["training_seconds"] = round(time.monotonic() - started, 3)
                    record["weights_changed_from_initial"] = detector.sha256 != self.initial.sha256
                    if not reused:
                        fit_path = root / "adapted_model" / "adaptation_report.json"
                        if fit_path.is_file():
                            fit = json.loads(fit_path.read_text())
                            record.update(fit_executed=True, optimizer_steps=fit["optimizer_steps"],
                                          fit_losses=fit["losses"])
                    record["candidate_model_sha256"] = detector.sha256
                    trial = await self._evaluate(current.index, current.code, detector, root / "candidate")
                    changes = alarm_changes(current.predictions, trial.pair.predictions)
                    chosen = choose_next(current, trial.pair, changes)
                    record.update(candidate_score=trial.pair.score, alarm_changes=changes,
                                  candidate_improved=trial.pair.score > current.score,
                                  candidate_adopted=chosen == trial.pair)
                    if old.review and trial.review:
                        record["model_comparison"] = compare_outputs(
                            old.validation_dir, trial.validation_dir, old.val, trial.val)
                    new, status = trial, "REUSED" if reused else "SUCCESS"
                except _REPLAY_ERRORS as exc:
                    if "candidate_model_sha256" not in record:
                        record["training_seconds"] = round(time.monotonic() - started, 3)
                    record.update(candidate_adopted=False, candidate_improved=False,
                                  failed_stage="replay" if "candidate_model_sha256" in record else "training")
                    status = "CANDIDATE_FAILED"
                    record["candidate_error_type"] = type(exc).__name__
        record["adaptation_status"] = status
        previous = selection.best
        selection.submit(current, *([new.pair] if new else []))
        record["promoted"] = selection.best != previous
        return new if new and record["candidate_adopted"] else old

    async def _round(self, prompt: str, feedback: dict, detector: Detector):
        selection, c = self.selection, self.config
        started = time.monotonic()
        index = selection.rounds + 1
        root = self.host / "rounds" / f"round_{index:04d}"
        root.mkdir(parents=True)
        print(f"[Graph Val] {index}/{c.max_rounds} detecting Train and Val", file=sys.stderr, flush=True)
        detections = await self._detections(detector, root, publish=True)
        prior_notes = notes_metadata(self.workdir)
        self._checks = 0
        self._active = (root, detector, detections[c.train_raw])
        try:
            turn = await self.worker.run_turn(self._prompt(prompt, feedback))
        finally:
            self._active = None
        notes = notes_metadata(self.workdir)
        record = {"round": index, "agent": _turn_metrics(turn), "self_checks": self._checks,
                  "notes_status": "MISSING" if notes is None else "UNCHANGED" if notes == prior_notes else "UPDATED",
                  "input_alarm_changes": self._input_changes,
                  "model_before_sha256": detector.sha256, "validation_raw_sha256": self._inputs[c.validation_raw],
                  "predictions_sha256": {name: detections[raw]["predictions_sha256"]
                      for name, raw in (("train", c.train_raw), ("validation", c.validation_raw))}}
        code, validation = root / "code", root / "validation"
        try:
            record["code_sha256"] = snapshot_code(self.workdir, code)
            old = await self._evaluate(index, code, detector, root, detections)
            # This is the only review stream allowed to mutate training evidence.
            evidence = self.ledger.update(index, validation / "agent_reviews.csv",
                                          validation / "repaired", root / "evidence", predictions=old.pair.predictions)
            chosen = await self._compare(old, evidence, root, record)
        except _REPLAY_ERRORS as exc:
            if not selection.valid(detector):
                detector = self.initial
            selection.submit()
            record.update(pipeline_status="INVALID", error_type=type(exc).__name__)
            feedback = {"round": index, "pipeline_status": "INVALID", "error_type": type(exc).__name__,
                        "required_action": "请复核两阶段脚本、原始行列坐标和复核表。按参考目录的相对路径、列名和顺序输出，再用 train_self_check() 检查。"}
            if isinstance(exc, ReviewFormatError):
                feedback["review_error"] = str(exc)
            if isinstance(exc, InvalidTrain):
                feedback["train"] = exc.feedback
        else:
            detector, review = chosen.pair.detector, chosen.review
            # Exactly one feedback score, after candidate selection. No self-check or diagnostic sees Val labels.
            cells = await asyncio.to_thread(score_validation_cells, c.validation_raw, c.validation_clean_split,
                                            Path(review["combined_predictions"]),
                                            reference=c.validation_gold if c.benchmark_profile else None)
            _write(root / "feedback_cell_metrics.json", cells)
            feedback = public_graph_feedback(chosen.val, cells, round_index=index,
                                             best_score=selection.best.score, promoted=record["promoted"])
            record.update(review_version=review["review_version"], review_outcomes=review["review_outcomes"],
                          reviewed_count=review["reviewed_count"], changed_count=review["changed_count"])
            feedback.update(train_score=_score(chosen.train), train_passed=True, train=train_feedback(chosen.train),
                            evidence_audit=record["evidence_audit"], adaptation_status=record["adaptation_status"],
                            review_version=review["review_version"], pseudo_label_counts=record["pseudo_label_counts"],
                            pseudo_count=record["pseudo_count"], review_outcomes=review["review_outcomes"],
                            charttime_coverage=review["charttime_coverage"],
                            detector_updated=detector.sha256 != record["model_before_sha256"])
            record.update(pipeline_status="VALID", combined_predictions=review["combined_predictions"],
                          review_report=str(Path(review["combined_predictions"]).parent / "report.json"),
                          train_score=_score(chosen.train), val_score=chosen.pair.score,
                          scored_model_bundle=str(detector.path), detector_updated=feedback["detector_updated"])
            # Compare the adopted evaluation (base, fallback or candidate), not the first replay.
            snapshot = await asyncio.to_thread(PipelineSnapshot.capture, chosen.pair.code,
                                               chosen.validation_dir, detector.sha256)
            self._progress.record(feedback, stale=selection.stale, self_checks=self._checks, snapshot=snapshot)
            record["progress"] = feedback["progress"]
        record.update(round_seconds=round(time.monotonic()-started, 3),
                      best_model_sha256=selection.best.detector.sha256 if selection.best else None,
                      model_after_sha256=detector.sha256, stale=selection.stale,
                      best_score=selection.best.score if selection.best else None,
                      best_round=selection.best.index if selection.best else None)
        _write(self.host / "selection.json", selection.history())
        _write(root / "round.json", record)
        _write(self.host / "public_feedback" / f"round_{index:04d}.json", feedback)
        try:
            (root / "round_summary.md").write_text(round_summary(feedback), encoding="utf-8")
        except OSError:
            # The canonical feedback JSON is already durable. This is a reading copy.
            print(f"[Graph Val] {index} could not save summary copy", file=sys.stderr, flush=True)
        return detector, feedback

    async def _diagnostic_replay(self, code, raw, variant, original, stage):
        if tree_sha256(raw) != self._inputs[raw]:
            raise ValueError("Val inputs changed")
        result, _ = await self._pipeline(code, raw, {"predictions": variant}, stage,
                                         conversion_predictions=original)
        scored = score_equal_weight_reference_directory(result, self.config.validation_gold, self.val_keys)
        if not train_replay_passed(scored):
            raise ValueError("invalid diagnostic outputs")
        return scored

    async def _freeze(self, reason: str) -> dict:
        from workflow.graph_frozen import freeze_pipeline
        selection, c = self.selection, self.config
        final = self.host / "final_replay"
        while selection.best:
            best = selection.best
            try:
                if (_model_weight_hash(best.detector.path) != best.detector.sha256
                        or tree_sha256(best.code) != best.code_hash):
                    raise ValueError("selected model or code changed after scoring")
                replay = await self._evaluate(best.index, best.code, best.detector, final)
                if replay.pair.score != best.score or replay.pair.code_hash != best.code_hash:
                    raise ValueError("selected combination did not reproduce the Val score")
            except _REPLAY_ERRORS as exc:
                selection.reject(best)
                _write(self.host / "selection.json", selection.history())
                final.mkdir(exist_ok=True)
                _write(final / "rejected.json", {"round": best.index, "model_sha256": best.detector.sha256,
                                                "error_type": type(exc).__name__})
                final.rename(self.host / f"rejected_replay_{len(selection.disqualified)}")
                continue
            # The selected pair has already reproduced. Check it once, outside
            # the rejection loop's exception handler, without changing selection.
            check = await check_standalone(
                code=best.code, code_hash=best.code_hash, raw=c.validation_raw,
                raw_hash=self._inputs[c.validation_raw], baseline=final / "validation",
                timeout=c.replay_timeout_seconds)
            check["selected_code_round"] = best.index
            _write(self.host / "standalone_check.json", check)
            if check["status"] != "PASS":
                report = {"status": "STANDALONE_CHECK_FAILED", "rounds": selection.rounds,
                          "stop_reason": reason, "selected_code_round": best.index,
                          "best_score": best.score, "code_sha256": best.code_hash,
                          "failed_stage": check["stage"], "error_type": check["error_type"]}
                _write(self.host / "run_report.json", report)
                return report
            frozen = freeze_pipeline(code_dir=best.code, model_bundle=best.detector.path,
                output_dir=self.host / "reproducible_snapshot", embedding_model_dir=c.embedding_model_dir,
                inference_config={"seed": c.seed, "batch_size": c.batch_size, "device": c.device})
            if frozen["code_sha256"] != best.code_hash or frozen["model_sha256"] != best.detector.sha256:
                raise RuntimeError("frozen artifacts do not match the selected pair")
            report = {"status": "SUCCESS_REPRODUCIBLE", "frozen_manifest_sha256": frozen["frozen_manifest_sha256"],
                "threshold": frozen["threshold"], "rounds": selection.rounds, "stop_reason": reason,
                "best_score": best.score, "reproducible_score": replay.pair.score, "selected_code_round": best.index,
                "selected_model_bundle": str(best.detector.path), "code_sha256": best.code_hash,
                "reproducible_snapshot": frozen["frozen_package"], "model_sha256": best.detector.sha256,
                "evidence_digest": best.detector.digest, "revoked_versions": len(selection.revoked),
                "rejected_replays": len(selection.disqualified), "standalone_check": check["status"],
                "standalone_identical": check["identical"]}
            if c.optimize_standalone:
                report["script_optimization"] = {"status": "PENDING"}
            _write(self.host / "run_report.json", report)
            # Diagnostics use a private copy. Even a failed control must never
            # disqualify the official pair, change patience, or re-enter training.
            try:
                diagnostic = await diagnose(root=self.host / "diagnostics", code=best.code,
                    code_hash=best.code_hash, raw=c.validation_raw, predictions=replay.pair.predictions,
                    baseline=final / "validation", score=replay.val, seed=c.seed, replay=self._diagnostic_replay)
                _write(self.host / "diagnostics" / "report.json", diagnostic)
                report["diagnosis"] = diagnostic["status"]
            except Exception as exc:
                report.update(diagnosis="FAILED", diagnosis_error=type(exc).__name__)
            _write(self.host / "run_report.json", report)
            return report
        raise RuntimeError("no valid and reproducible combination; no frozen package created")

    async def run(self, prompt: str) -> dict[str, Any]:
        self._prepare(prompt)
        detector, feedback = self.initial, {}
        try:
            if self.worker is None:
                self.worker = self._create_worker()
            await self.worker.start()
            while not (reason := self.selection.stop(self.config)):
                detector, feedback = await self._round(prompt, feedback, detector)
            report = await self._freeze(reason)
        except BaseException as exc:
            _write(self.host / "run_report.json", {"status": "FAILED", "rounds": self.selection.rounds,
                "error_type": type(exc).__name__, "last_model_bundle": str(detector.path),
                "last_model_sha256": detector.sha256})
            raise
        finally:
            if self.worker is not None:
                await self.worker.close()
            if self.worker_log:
                self.worker_log.close()
        # A separate, tool-free turn after the Val worker has exited. Never
        # change the selected graph pair, score, patience or training history.
        if report["status"] == "SUCCESS_REPRODUCIBLE" and self.config.optimize_standalone:
            from workflow.graph_optimization import optimize_standalone
            try:
                report["script_optimization"] = await optimize_standalone(
                    host=self.host, winner=report, timeout=self.config.replay_timeout_seconds,
                    inputs={"train": self.config.train_raw, "validation": self.config.validation_raw})
            except asyncio.CancelledError:
                report["script_optimization"] = {"status": "ORIGINAL", "reason": "interrupted"}
                _write(self.host / "run_report.json", report)
                raise
            _write(self.host / "run_report.json", report)
        return report


def _model_weight_hash(model: Path) -> str:
    import hashlib
    value = hashlib.sha256()
    with (model / "weights.pt").open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()
