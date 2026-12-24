"""Bind the MIMIC graph reports to a single frozen replay. No Agent or graph inference."""
from __future__ import annotations

import csv
import fcntl
import hashlib
from pathlib import Path
import tempfile

from agent.harness import directory_sha256
from agent.test_harness import _GraphBinding, _atomic_json, _sanitize_score_report
from benchmarks.profiles import Inputs, digest
from benchmarks.reporting import CALIBERS, build_mimic_indexes, mimic_reports, read_json
from graph.profiles import GRAPH_PROFILES, graph_profile
from scoring.final import score_final
from scoring.score_joint_cells import _read_keys, score_split
from workflow.graph_replay import tree_sha256


def require(ok, message):
    if not ok:
        raise ValueError(message)


def _sha(path):
    require(path.is_file() and not path.is_symlink(), f"评分文件缺失或为链接 {path.name}")
    return digest(path)


def _historical_log(split, original, original_hash):
    """Only allow row-preserving omission of cell updates to absent output columns."""
    filtered = split / "modification_log_reference_columns.csv"
    if not filtered.exists():
        return original, original_hash
    filtered_hash = _sha(filtered)
    if filtered_hash != original_hash:
        from scoring.compute_error_metrics import RAW_TO_OUTPUT
        allowed = {}
        for table, (filename, _) in RAW_TO_OUTPUT.items():
            with (split / "reference" / filename).open(encoding="utf-8-sig", newline="") as stream:
                allowed[table] = set(next(csv.reader(stream)))
        with (original.open(encoding="utf-8-sig", newline="") as full,
              filtered.open(encoding="utf-8-sig", newline="") as partial):
            rows, retained = csv.reader(full, strict=True), csv.reader(partial, strict=True)
            header = next(rows)
            require(header == next(retained, None), "参考列日志表头不一致")
            op, table, column = (header.index(k) for k in ("operation", "raw_file", "column"))
            for row in rows:
                if row[op] == "cell_update" and row[column] not in allowed[row[table]]:
                    continue
                require(row == next(retained, None), "参考列日志与原始日志不匹配")
            require(next(retained, None) is None, "参考列日志含多余记录")
    return filtered, filtered_hash


class GraphReports:
    """One private scoring context shared by graph test/run and score-only retries."""

    def __init__(self, cfg, args):
        require(cfg.benchmark_profile in GRAPH_PROFILES, "图联合评分需要已登记的正式配置")
        require(args.prompt_file is not None, "请通过 --prompt-file 指定本次图实验的提示词")
        self.val = val = cfg.experiment_dir
        self.binding = None
        self.host = val.parent / "test/host"
        self.package = self.host / "test_result_package"
        self.clean = args.clean_root.resolve() / "test"
        dataset = args.test_raw.resolve().parent.parent
        self.inputs = Inputs(cfg.benchmark_profile, dataset, dataset)
        paths, spec = self.inputs.paths, self.inputs.spec
        source = read_json(val / "host/run_manifest.json")
        self.validation = report = read_json(val / "host/run_report.json")
        prompt_hash = hashlib.sha256(args.prompt_file.read_text(encoding="utf-8").encode()).hexdigest()
        config = source["configuration"]
        require(source.get("mode") == "graph_adaptive_val" and config.get("benchmark_profile") == self.inputs.profile
                and source.get("prompt_sha256") == prompt_hash
                and config["experiment_dir"] == str(val)
                and config["evaluation_manifest"] == str(cfg.evaluation_manifest)
                and source.get("evaluation_manifest_sha256") == _sha(cfg.evaluation_manifest)
                == spec["evaluation_manifest_sha256"], "图实验 Val 目录、提示词或评分配置不符")
        require(args.test_gold.resolve() == paths["test-gold"] and args.test_raw.resolve() == paths["test-raw"]
                and _sha(paths["dataset-manifest"]) == spec["dataset_manifest_sha256"],
                "Test 必须来自同一个固定版本的数据集，使用 test/raw 和 test/reference")
        for name in ("train_raw", "train_reference", "validation_raw", "validation_gold"):
            require(config[name] == str(getattr(cfg, name)) == str(paths[name.replace("_", "-")]),
                    "图实验 Train、Val 与 Test 的源数据集不一致")
        require(source["train_reference"] == str(cfg.train_reference)
                and source["train_raw_sha256"] == tree_sha256(cfg.train_raw)
                and source["validation_raw_sha256"] == tree_sha256(cfg.validation_raw),
                "图实验 Train 或 Val 原表已经改变")
        key = graph_profile(self.inputs.profile).split_key
        for split in ("train", "validation", "test"):
            dirty = dataset / split
            clean = self.clean.parent / ("val" if split == "validation" else split)
            require(_sha(dirty / "keys.csv") == spec["keys_sha256"][split]
                    and _read_keys(clean, key) == _read_keys(dirty, key), f"{split} 的 keys 不匹配")
            require((clean / "raw").is_dir() and (dirty / "raw").is_dir(), f"{split} 缺少原表")
        self.tables = read_json(cfg.evaluation_manifest)["files"]
        for name in self.tables:
            require((paths["test-gold"] / name).is_file(), "Test 参考表不完整")
        snapshot = val / "host/reproducible_snapshot"
        snapshot_hash = directory_sha256(snapshot)
        attestation = val.parent / "preflight/host/preflight_attestation.json"
        preflight = read_json(attestation)
        graph = _GraphBinding.load(snapshot)
        preflight_report = read_json(attestation.parent / "run_report.json")
        require(graph and report["status"] == "SUCCESS_REPRODUCIBLE"
                and report["reproducible_snapshot"] == str(snapshot) and not snapshot.is_symlink()
                and preflight["status"] == "SUCCESS" and preflight["frozen_snapshot_sha256"] == snapshot_hash
                and preflight.get("graph") == graph.identity and preflight_report["status"] == "SUCCESS"
                and preflight_report["preflight_attestation_sha256"] == _sha(attestation),
                "Val 最佳组合、冻结快照与预检不匹配")
        self.identity = graph.identity
        split = self.inputs.split
        # The immutable Val manifest fixes the scoring contract for Test and
        # score-only retries. Only pre-final archives have no scope marker.
        scope = source.get("error_metrics_scope")
        require(scope == "final" or (scope is None and self.inputs.profile == "k29-1p6"),
                "无法识别 Val 错误评分口径")
        self.final = scope == "final"
        self.source = {
            "schema_version": 2 if self.final else 1, "profile": self.inputs.profile, "prompt_sha256": prompt_hash,
            "validation_manifest_sha256": graph.identity["validation_manifest_sha256"],
            "validation_report_sha256": graph.identity["validation_report_sha256"],
            "frozen_manifest_sha256": graph.identity["frozen_manifest_sha256"],
            "frozen_snapshot_sha256": snapshot_hash, "model_sha256": report["model_sha256"],
            "code_sha256": report["code_sha256"], "preflight_attestation_sha256": _sha(attestation),
            "evaluation_manifest_sha256": spec["evaluation_manifest_sha256"],
            "dataset_manifest_sha256": spec["dataset_manifest_sha256"], "keys_sha256": spec["keys_sha256"],
            "native_log_sha256": _sha(split / "mimic_native_error_log.csv"),
        }
        if self.final:
            self.source["error_metrics_scope"] = "final"
        else:
            complete = split / "modification_log.csv"
            log_hash = _sha(complete)
            self.log, historical_hash = _historical_log(split, complete, log_hash)
            self.source.update(injection_log_sha256=log_hash, historical_log=self.log.name,
                               historical_log_sha256=historical_hash, calibers=CALIBERS)

    def _binding(self):
        manifest = read_json(self.host / "run_manifest.json")
        snapshot = self.source["frozen_snapshot_sha256"]
        reserved = read_json(self.val / "host/test_reservation.json")
        require(manifest["mode"] == "strict_one_shot_test"
                and manifest.get("graph") == self.identity
                and reserved["test_experiment"] == str(self.host.parent)
                and reserved["frozen_snapshot_sha256"] == snapshot
                and read_json(self.host / "scoring_started.json")["frozen_snapshot_sha256"] == snapshot
                and manifest["validation_experiment"] == str(self.val)
                and manifest["test_raw"] == str(self.inputs.paths["test-raw"])
                and all(manifest[k] == self.source[k] for k in
                        ("frozen_snapshot_sha256", "preflight_attestation_sha256", "evaluation_manifest_sha256"))
                and snapshot == directory_sha256(self.host / "frozen_snapshot")
                == read_json(self.host / "test_started.json")["frozen_snapshot_sha256"],
                "Test 未绑定本次 Val、切分或冻结快照")
        require(self.package.is_dir() and self.package.resolve() == self.package
                and all((self.package / table).is_file() for table in self.tables)
                and (self.package / "graph_detection.zip").is_file(), "缺少本次 Test 结果包或逐格证据")
        # Read Test rows only after the one-shot replay has produced its complete package.
        return {**self.source, "raw_sha256": tree_sha256(self.inputs.paths["test-raw"]),
                "reference_sha256": tree_sha256(self.inputs.paths["test-gold"]),
                "clean_raw_sha256": tree_sha256(self.clean / "raw"),
                "test_manifest_sha256": _sha(self.host / "run_manifest.json"),
                "test_started_sha256": _sha(self.host / "test_started.json"),
                "scoring_started_sha256": _sha(self.host / "scoring_started.json"),
                "test_reservation_sha256": _sha(self.val / "host/test_reservation.json"),
                "package_sha256": tree_sha256(self.package)}

    def seal(self, package):
        """Called exactly once, after a successful replay and before composite scoring."""
        require(package == self.package, "重放结果目录不符")
        path = self.host / "graph_result_seal.json"
        require(not path.exists(), "本次 Test 已绑定结果")
        self.binding = self._binding()
        _atomic_json(path, self.binding)

    async def _composite(self, report, harness, path, cached):
        if cached:
            score = read_json(path)
        else:
            result = await harness.score_runner(self.package, self.inputs.paths["test-gold"],
                                                harness.config.evaluation_manifest, harness.config.scoring_timeout_seconds)
            require(result.status == "SUCCESS" and result.report is not None, "Test 综合分补算失败")
            score = _sanitize_score_report(result.report, hidden_roots=(self.inputs.paths["test-gold"], self.package))
            _atomic_json(path, score)
        value = score["metrics"]["composite_score"]
        require(0 <= value <= 1 and (not report["scored"] or report["score"] == value), "Test 综合分与重放报告不符")
        return value

    def _indexes(self, scratch, completed, receipts):
        # SQLite files contain private rows. Never publish them in the metric directory.
        cache = self.host / ".graph_indexes"
        if cache.exists():
            require(cache.is_dir() and not cache.is_symlink()
                    and completed.get("indexes_sha256") == tree_sha256(cache), "私有评分索引摘要不匹配")
        else:
            fresh = scratch / "indexes"
            build_mimic_indexes(self.inputs, self.package, fresh)
            fresh.chmod(0o700)
            completed["indexes_sha256"] = tree_sha256(fresh)
            _atomic_json(receipts, completed)
            fresh.rename(cache)
        return cache

    async def score(self, harness):
        """Resume missing metrics only. Never call harness.run or replay_runner here."""
        with (self.host / "score.lock").open("a") as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise ValueError("本次图实验正在评分") from None
            binding = self.binding or self._binding()
            require(binding == read_json(self.host / "graph_result_seal.json"), "评分来源或 Test 结果已改变")
            report = read_json(self.host / "run_report.json")
            require(report["replay_status"] == "SUCCESS" and report["test_execution_count"] == 1
                    and report["result_package"] == str(self.package)
                    and report["frozen_snapshot_sha256"] == binding["frozen_snapshot_sha256"]
                    and ((report["status"] == "SUCCESS" and report["scored"] is True)
                         or (report["status"] in ("SCORING_FAILED", "INTERRUPTED") and report["phase"] == "scoring"
                             and report["scored"] is False)), "只允许对已完成一次冻结重放的 Test 补算")
            reports = self.host / "error_metrics"
            reports.mkdir(mode=0o700, exist_ok=True)
            require(reports.resolve() == reports, "评分目录不能使用链接")
            source_path = reports / "source.json"
            if source_path.exists():
                require(read_json(source_path) == binding, "已有评分与本次图实验绑定不一致")
            else:
                _atomic_json(source_path, binding)
            index = reports / "completed.json"
            done = read_json(index) if index.exists() else {}
            if done:
                require(done.get("source_sha256") == _sha(source_path), "评分完成记录与本次来源不匹配")
            else:
                done["source_sha256"] = _sha(source_path)

            def current(path):
                return path.is_file() and done.get(path.name) == _sha(path)

            def publish(path):
                done[path.name] = _sha(path)
                _atomic_json(index, done)

            score_path = self.host / "score_report.json"
            cached = current(score_path) or (report["scored"] and score_path.name not in done
                                             and score_path.is_file() and not score_path.is_symlink())
            composite = await self._composite(report, harness, score_path, cached)
            publish(score_path)
            cell_path = self.host / "test_cell_metrics.json"
            if not current(cell_path):
                scorer = score_final if self.final else score_split
                cells = scorer(self.inputs.split, self.clean, evidence=self.package / "graph_detection.zip")
                required = ["raw_sha256", "model_sha256", "native_log_sha256"]
                if not self.final:
                    required.append("injection_log_sha256")
                require(cells["status"] == "PASS" and all(cells[k] == binding[k] for k in required),
                        "逐格证据不属于本次冻结组合")
                _atomic_json(cell_path, cells)
                publish(cell_path)
            cells = read_json(cell_path)
            if self.final:
                require(cells.get("caliber") == "final", "逐格评分口径不一致")
                path = reports / "final.json"
                if not current(path):
                    _atomic_json(path, cells)
                    publish(path)
                missing = []
            else:
                missing = [k for k in (*CALIBERS, "native_string") if not current(reports / f"{k}.json")]
            if missing:
                with tempfile.TemporaryDirectory(prefix=".scoring-", dir=self.host) as tmp:
                    cache = self.host / ".graph_indexes"
                    if set(missing).intersection(CALIBERS):
                        cache = self._indexes(Path(tmp), done, index)

                    def commit(name):
                        path = reports / f"{name}.json"
                        (Path(tmp) / path.name).replace(path)
                        publish(path)
                    mimic_reports(self.inputs, self.package, Path(tmp), cache, names=missing,
                                  modification_log=self.log, completed=commit, indexed=True)
            summary = self._summary(composite, cells, reports)
            with tempfile.TemporaryDirectory(prefix=".summary-", dir=self.host) as tmp:
                path = Path(tmp) / "joint_report.md"
                path.write_text(_markdown(summary), encoding="utf-8")
                path.replace(self.host / path.name)
            _atomic_json(self.host / "joint_report.json", summary)
            return summary

    def _summary(self, value, cells, reports):
        if self.final:
            return {
                "status": "PASS", "profile": self.inputs.profile, "test_execution_count": 1,
                "frozen_snapshot_sha256": self.source["frozen_snapshot_sha256"],
                "composite": {"validation": self.validation["best_score"],
                              "validation_replay": self.validation["reproducible_score"], "test": value},
                "error_metrics_scope": "final", "alignment": cells["alignment"], "final": cells["groups"]["all"],
            }
        historical = {}
        for name in CALIBERS:
            data = read_json(reports / f"{name}.json")
            historical[name] = {k: data[k] for k in ("numeric_compare", "recover_clean_key", "clean_from_gold",
                                                      "exclude_rows_not_in_gold", "evaluated", "detection", "repair")}
        native = read_json(reports / "native_string.json")
        return {
            "status": "PASS", "profile": self.inputs.profile, "test_execution_count": 1,
            "frozen_snapshot_sha256": self.source["frozen_snapshot_sha256"],
            "composite": {"validation": self.validation["best_score"],
                          "validation_replay": self.validation["reproducible_score"], "test": value},
            "groups": cells["groups"], "alignment": cells["alignment"],
            "source_positive_counts": cells["source_positive_counts"],
            "historical_log": self.log.name, "historical": historical,
            "native_string": {k: native[k] for k in ("n_native_cells", "repair_rate", "detection_rate")},
        }


def _markdown(summary):
    """Shareable comparison table, limited to counts, rates and the snapshot digest."""
    def show(value):
        return "未生成" if value is None else f"{value:.6f}"

    scores = summary["composite"]
    lines = [
        f"# {graph_profile(summary['profile']).label} {summary['profile'].split('-')[1].replace('p', '.')}% 联合清洗评估", "",
        f"冻结快照 SHA-256 `{summary['frozen_snapshot_sha256']}`。Test 重放 1 次。", "",
        "| Val 最佳综合分 | Val 冻结重放 | Test 综合分 |", "|---:|---:|---:|",
        "| " + " | ".join(show(scores[k]) for k in ("validation", "validation_replay", "test")) + " |", "",
    ]
    if summary.get("error_metrics_scope") == "final":
        cells = summary["final"]
        lines.extend(["## Test 错误评估 · final", "",
                      f"标准交付列共计 {cells['scored_original_cells']:,} 个原始格，其中 {cells['effective_error_cells']:,} 个错误。",
                      f"排除 {summary['alignment']['added_rows']:,} 条物理新增行。原生错误按修复目标覆盖，检测只计脚本明确报警。", "",
                      "| 指标 | TP | FP | FN | P | R | F1 |", "|---|---:|---:|---:|---:|---:|---:|"])
        for key, title in (("detection", "检测"), ("repair", "修复")):
            row = cells[key]
            lines.append(f"| {title} | {row['tp']} | {row['fp']} | {row['fn']} | "
                         f"{show(row['precision'])} | {show(row['recall'])} | {show(row['f1'])} |")
        return "\n".join(lines) + "\n"
    lines += [
        "## Test 原表逐格评估", "",
        f"使用完整注入日志、干净原表和原生修复目标。另计物理插入行 {summary['alignment']['added_rows']} 条。", "",
        "| 范围 | 指标 | TP | FP | FN | P | R | F1 |", "|---|---|---:|---:|---:|---:|---:|---:|",
    ]
    for group, title in (("all", "全部"), ("icu_chartevents_charttime", "chartevents.charttime"), ("other", "其余字段")):
        for metric, label in (("graph", "纯图检测"), ("combined", "联合检测"), ("repair", "实际修复")):
            row = summary["groups"][group][metric]
            lines.append(f"| {title} | {label} | {row['tp']} | {row['fp']} | {row['fn']} | "
                         f"{show(row['precision'])} | {show(row['recall'])} | {show(row['f1'])} |")
    group = summary["groups"]["all"]
    lines.extend([
        "", f"联合检测弃判 {group['combined']['abstained']} 格，覆盖率 {show(group['combined']['coverage'])}。"
            f"错误格改成其他错误值 {group['repair']['wrong_new_value_on_error']} 格，"
            f"误改正常格 {group['repair']['changed_previously_clean']} 格。", "",
        "## Test 结果包的历史评分", "",
        f"七种口径使用 `{summary['historical_log']}`。与无图实验对照时应匹配口径及日志。", "",
        "| 口径 | 检测 P | 检测 R | 检测 F1 | 修复 P | 修复 R | 修复 F1 |", "|---|---:|---:|---:|---:|---:|---:|",
    ])
    for name, data in summary["historical"].items():
        values = [show(data[stage][key]) for stage in ("detection", "repair") for key in ("P", "R", "F1")]
        lines.append(f"| {name} | " + " | ".join(values) + " |")
    native = summary["native_string"]
    lines.extend(["", f"原生错误单独按严格字符串比较，共 {native['n_native_cells']} 格，"
                  f"检测率 {show(native['detection_rate'])}，修复率 {show(native['repair_rate'])}。", ""])
    return "\n".join(lines)
