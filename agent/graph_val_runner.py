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
from typing import Any

from agent.harness import HarnessProgress, _RedactingTee, _turn_metrics, record_round_score
from agent.harness_sandbox import require_path_isolated, sandbox_visible_recursive_roots
from agent.worker_client import JsonlWorkerClient, SandboxedWorkerConfig, build_sandboxed_worker_launch
from workflow.graph_pseudo import select_reviewed_cells
from workflow.graph_replay import execute_stage, load_graph_submission, snapshot_code, tree_sha256
from workflow.harness_evaluation import load_evaluation_manifest, public_feedback_from_equal_weight_report, score_equal_weight_reference_directory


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


class RGCNBackend:
    """The trainer receives only explicit source training assets and pseudo labels."""
    def __init__(self, config: GraphValConfig, *, embedding_backend: Any = None):
        from workflow.graph_val_cache import ValidationDetectionCache
        self.cache = ValidationDetectionCache(config.experiment_dir / "host")
        self.source = (config.source_graph_dir, config.source_supervision_dir, config.source_embedding_dir)
        self.inference = dict(embedding_backend=embedding_backend, embedding_model_dir=config.embedding_model_dir,
                              device=config.device, seed=config.seed, batch_size=config.batch_size)
        self.training = dict(epochs=config.epochs, learning_rate=config.learning_rate, pseudo_weight=config.pseudo_weight)

    def detect(self, raw_root: Path, model_bundle: Path, output_dir: Path) -> dict[str, Any]:
        from graph.cell_runtime import run_detection
        return self.cache.detect(run_detection, raw_dir=raw_root, model_bundle=model_bundle,
                                 output_dir=output_dir, **self.inference)

    def adapt(self, parent_bundle: Path, original_root: Path, repaired_root: Path, pseudo_cells: Path, output_dir: Path) -> dict[str, Any]:
        from graph.cell_adaptation import run_adaptation
        return run_adaptation(parent_bundle=parent_bundle, source_graph_dir=self.source[0],
            source_supervision_dir=self.source[1], source_embedding_dir=self.source[2],
            original_raw_dir=original_root, target_raw_dir=repaired_root, pseudo_cells=pseudo_cells, output_dir=output_dir,
            **self.inference, **self.training)


def _write(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def _publish_predictions(workdir: Path, source: Path) -> None:
    # Pin both directories. The worker may have replaced entries between rounds.
    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW
    work = os.open(workdir, flags)
    try:
        try:
            os.mkdir("inputs", mode=0o700, dir_fd=work)
        except FileExistsError:
            pass
        inputs = os.open("inputs", flags, dir_fd=work)
        try:
            temp = ".predictions-" + secrets.token_hex(16)
            fd = os.open(temp, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600, dir_fd=inputs)
            try:
                with os.fdopen(fd, "wb") as target, source.open("rb") as stream:
                    shutil.copyfileobj(stream, target)
                os.replace(temp, "predictions.csv", src_dir_fd=inputs, dst_dir_fd=inputs)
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


def train_replay_passed(report: dict[str, Any]) -> bool:
    """Check actual counts and structure, not a rounded composite score."""
    files = report.get("file_reports") or []
    details = report.get("detail_metrics") or {}
    if (report.get("status") != "SUCCESS" or not files or report.get("extra_result_files")
            or details.get("reference_file_count") != len(files)
            or details.get("matched_file_count") != len(files)):
        return False
    for item in files:
        if (item.get("status") != "compared" or item.get("missing_columns") or item.get("extra_columns")
                or item.get("missing_key_columns") or item.get("reference_columns") != item.get("result_columns")):
            return False
        counts = [item.get(name) for name in ("reference_rows", "result_rows", "matched_key_rows", "exact_row_matches")]
        if any(not isinstance(value, int) or value < 0 for value in counts) or len(set(counts)) != 1:
            return False
    return True


class GraphValidationRunner:
    def __init__(self, config: GraphValConfig, *, worker: Any = None, backend: Any = None):
        self.config = config
        self.experiment = config.experiment_dir.expanduser().resolve()
        self.workdir = self.experiment / "agent_workdir"
        self.host = self.experiment / "host"
        self.worker = worker
        self.backend = backend or RGCNBackend(config)
        self.worker_log = None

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
        self.val_keys = load_evaluation_manifest(c.evaluation_manifest, c.validation_gold)
        self.train_keys = load_evaluation_manifest(c.evaluation_manifest, c.train_reference)
        self.experiment.mkdir(parents=True, exist_ok=False)
        self.workdir.mkdir()
        self.host.mkdir()
        _write(self.host / "run_manifest.json", {"schema_version": 2, "mode": "graph_adaptive_val",
            "target_supervision": "explicit_agent_reviews", "initial_model_sha256": initial_hash,
            "train_reference": str(c.train_reference.resolve()),
            "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest(),
            "skills": {p.parent.name: hashlib.sha256(p.read_bytes()).hexdigest()
                       for p in sorted((c.project_root / "skills").glob("*/SKILL.md"))},
            "model_switch": "every_successful_update", "threshold": "inherited_from_initial_model",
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
            stream_limit=64 * 1024 * 1024, output=_RedactingTee((self.worker_log,), tuple(str(v) for v in secrets if v)))

    async def _detect(self, raw: Path, model: Path, output: Path) -> dict[str, Any]:
        return await asyncio.to_thread(self.backend.detect, raw, model, output)

    async def _pipeline(self, code: Path, raw: Path, detection: dict[str, Any], root: Path,
                        *, train_passed: bool | None = None) -> tuple[Path, dict[str, Any]]:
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
                                         reviews_path=reviews, output_dir=root / "review", train_passed=train_passed)
        await execute_stage(workdir=code, argv=submission.convert_argv, raw_root=repaired, predictions=predictions,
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
            "Current detections: inputs/predictions.csv. Write graph_submission.json and declared reproducible code. "
            "Repair must preserve input file names, column order and row positions; conversion then creates the target format. "
            "The repair script must also write a CSV using os.environ['GRAPH_REVIEW_PATH'] when provided. "
            "Header: table,raw_row_index,column,decision,original_value,repaired_value,repair_confirmed. "
            "Use the relative table name without .csv, a 1-based original row number, and the exact CSV field strings. "
            "For each actually reviewed cell, decision is error, clean, or uncertain for the ORIGINAL value. "
            "Set repair_confirmed to 1 only for an error with an evidence-backed replacement; otherwise use 0, "
            "leave the value unchanged, and repeat its original value in repaired_value. Account for every edit. "
            "Review graph alarms, recording explicitly verified false alarms as clean. Inspect rows beyond graph "
            "alarms when rules identify additional errors. Independently examine every icu/chartevents.charttime, "
            "including graph-negative cells. Record uncertain when the available evidence is insufficient. "
            "Never label untouched cells clean by default. A header-only CSV is valid when no cells were reviewed. "
            "The host executes both stages from scratch on Train and Val, provides aggregate feedback, and fine-tunes the detector. "
            "Use detection coordinates, never access private labels. Outputs are fresh directories supplied dynamically. "
            "The following argv is an example; scripts and all required helper/config files must be declared in code_files.\n"
            + json.dumps(contract, ensure_ascii=False) + "\nFeedback:\n" + json.dumps(feedback, ensure_ascii=False))

    async def run(self, prompt: str) -> dict[str, Any]:
        self._prepare(prompt)
        progress, feedback = HarnessProgress(), {}
        model = self.config.model_bundle.resolve()
        best = None
        last_eligible = None
        raw_identity = tree_sha256(self.config.validation_raw)
        try:
            if self.worker is None:
                self.worker = self._create_worker()
            await self.worker.start()
            while not progress.stop_reason:
                index = progress.round_index + 1
                print(f"[Graph Val] round {index}/{self.config.max_rounds}: detect original Val", file=sys.stderr)
                root = self.host / "rounds" / f"round_{index:04d}"
                root.mkdir(parents=True)
                detection = await self._detect(self.config.validation_raw, model, root / "detection")
                _publish_predictions(self.workdir, Path(detection["predictions"]))
                turn = await self.worker.run_turn(self._prompt(prompt, feedback))
                code = root / "code"
                record = {"round": index, "agent": _turn_metrics(turn), "scored_model_bundle": str(model), "model_before_sha256": detection["model_sha256"],
                          "validation_raw_sha256": raw_identity}
                try:
                    snapshot_code(self.workdir, code)
                    train_detection = await self._detect(self.config.train_raw, model, root / "train_detection")
                    train_result, _ = await self._pipeline(code, self.config.train_raw, train_detection, root / "train")
                    train_report = score_equal_weight_reference_directory(train_result, self.config.train_reference, self.train_keys)
                    train_score = _score(train_report)
                    train_passed = train_replay_passed(train_report)
                    val_root = root / "validation"
                    result, selected = await self._pipeline(code, self.config.validation_raw, detection,
                                                           val_root, train_passed=train_passed)
                    val_report = score_equal_weight_reference_directory(result, self.config.validation_gold, self.val_keys)
                    val_score = _score(val_report)
                except (ValueError, RuntimeError, OSError, KeyError, csv.Error) as exc:
                    progress, _ = record_round_score(progress, 0, max_rounds=self.config.max_rounds,
                        patience=self.config.patience, target_score=self.config.target_score, eligible_for_promotion=False)
                    feedback = {"round": index, "pipeline_status": "INVALID", "error_type": type(exc).__name__,
                                "required_action": "Replay both stages using schema v2. Check review coordinates, values and decisions; preserve rows and pass all Train examples."}
                    record.update(pipeline_status="INVALID", error_type=type(exc).__name__, pseudo_count=0,
                                  model_after_sha256=detection["model_sha256"])
                    _write(root / "round.json", record)
                    _write(self.host / "public_feedback" / f"round_{index:04d}.json", feedback)
                    continue
                if train_passed:
                    last_eligible = ScoredCombination(index, model, code, val_score, detection["model_sha256"], tree_sha256(code))
                    if best is None or val_score > best.score:
                        best = last_eligible
                print(f"[Graph Val] round {index}: pseudo samples={selected['accepted_count']}; adapting", file=sys.stderr)
                if selected["accepted_count"] and not self.config.source_embedding_dir.is_dir():
                    deadline = time.monotonic() + self.config.source_ready_timeout_seconds
                    print("[Graph Val] waiting for verified source embeddings", file=sys.stderr, flush=True)
                    while not self.config.source_embedding_dir.is_dir():
                        remaining = deadline - time.monotonic()
                        if remaining <= 0:
                            raise RuntimeError("source embeddings did not become ready for adaptation")
                        await asyncio.sleep(min(30, remaining))
                adaptation = await asyncio.to_thread(
                    self.backend.adapt, model, self.config.validation_raw, val_root / "repaired",
                    Path(selected["pseudo_cells"]), root / "adapted_model",
                )
                if adaptation.get("status") not in {"SUCCESS", "SKIPPED_NO_PSEUDO"}:
                    raise RuntimeError("detector adaptation did not complete")
                model = Path(adaptation["model_bundle"]).resolve()
                model_after = _model_weight_hash(model)
                progress, decision = record_round_score(progress, val_score, max_rounds=self.config.max_rounds,
                    patience=self.config.patience, target_score=self.config.target_score, eligible_for_promotion=train_passed)
                feedback = public_feedback_from_equal_weight_report(val_report, round_index=index,
                    best_score=max(progress.best_score, 0), promoted=decision.promoted, restored_best=False)
                feedback.update(train_score=train_score, train_passed=train_passed, pseudo_count=selected["accepted_count"],
                                review_outcomes=selected["review_outcomes"], charttime_coverage=selected["charttime_coverage"],
                                detector_updated=adaptation["status"] == "SUCCESS")
                record.update(combined_predictions=selected["combined_predictions"],
                    review_report=str(val_root / "review" / "report.json"), pseudo_label_counts=selected["pseudo_counts"],
                    pipeline_status="VALID", train_score=train_score, val_score=val_score,
                    pseudo_count=selected["accepted_count"], adaptation_status=adaptation["status"], model_after_sha256=model_after,
                    code_sha256=tree_sha256(code))
                _write(root / "train_score.json", train_report)
                _write(root / "val_score.json", val_report)
                _write(root / "round.json", record)
                _write(self.host / "public_feedback" / f"round_{index:04d}.json", feedback)
            if best is None or last_eligible is None:
                raise RuntimeError("no pipeline passed Train replay; no frozen package created")
            if tree_sha256(self.config.validation_raw) != raw_identity:
                raise RuntimeError("original Val input changed during execution")
            # The last update may have produced weights that have never scored a Val round.
            if model != last_eligible.model:
                replay_error = None
                try:
                    last_score = await self._replay_score(model, last_eligible.code, self.host / "post_update_replay")
                except (ValueError, RuntimeError, OSError, KeyError, csv.Error) as exc:
                    last_score = None
                    replay_error = type(exc).__name__
                _write(self.host / "post_update_candidate.json", {
                    "scored_model_bundle": str(model), "model_sha256": _model_weight_hash(model),
                    "code_round": last_eligible.round_index, "code_sha256": last_eligible.code_hash,
                    "eligible": last_score is not None, "val_score": last_score, "replay_error": replay_error})
                if last_score is not None and last_score > best.score:
                    best = ScoredCombination(last_eligible.round_index, model, last_eligible.code, last_score,
                                             _model_weight_hash(model), last_eligible.code_hash)
            if _model_weight_hash(best.model) != best.model_hash or tree_sha256(best.code) != best.code_hash:
                raise RuntimeError("selected model or code changed after scoring")
            final_score = await self._replay_score(best.model, best.code, self.host / "final_replay")
            if final_score != best.score:
                raise RuntimeError("selected combination did not reproduce its Train check and Val score")
            from workflow.graph_frozen import freeze_pipeline
            frozen = freeze_pipeline(code_dir=best.code, model_bundle=best.model, output_dir=self.host / "reproducible_snapshot",
                                     embedding_model_dir=self.config.embedding_model_dir,
                                     inference_config={"seed": self.config.seed, "batch_size": self.config.batch_size, "device": self.config.device})
            report = {"status": "SUCCESS_REPRODUCIBLE", "rounds": progress.round_index, "stop_reason": progress.stop_reason,
                "best_score": best.score, "reproducible_score": final_score, "selected_code_round": best.round_index,
                "selected_model_bundle": str(best.model), "code_sha256": best.code_hash,
                "reproducible_snapshot": frozen["frozen_package"], "model_sha256": best.model_hash}
            _write(self.host / "run_report.json", report)
            return report
        except BaseException as exc:
            _write(self.host / "run_report.json", {"status": "FAILED", "rounds": progress.round_index,
                "error_type": type(exc).__name__, "last_model_bundle": str(model), "last_model_sha256": _model_weight_hash(model)})
            raise
        finally:
            if self.worker is not None:
                await self.worker.close()
            if self.worker_log:
                self.worker_log.close()

    async def _replay_score(self, model: Path, code: Path, root: Path) -> float | None:
        train_detect = await self._detect(self.config.train_raw, model, root / "train_detection")
        train_result, _ = await self._pipeline(code, self.config.train_raw, train_detect, root / "train")
        if not train_replay_passed(score_equal_weight_reference_directory(train_result, self.config.train_reference, self.train_keys)):
            return None
        val_detect = await self._detect(self.config.validation_raw, model, root / "detection")
        result, _ = await self._pipeline(code, self.config.validation_raw, val_detect, root / "validation")
        return _score(score_equal_weight_reference_directory(result, self.config.validation_gold, self.val_keys))


@dataclass(frozen=True)
class ScoredCombination:
    round_index: int
    model: Path
    code: Path
    score: float
    model_hash: str
    code_hash: str


def _model_weight_hash(model: Path) -> str:
    import hashlib
    value = hashlib.sha256()
    with (model / "weights.pt").open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            value.update(block)
    return value.hexdigest()
