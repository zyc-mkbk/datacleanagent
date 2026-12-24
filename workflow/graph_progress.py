"""Short, agent-visible guidance derived from the selected round's public feedback."""
from __future__ import annotations

import hashlib
import stat
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from workflow.graph_pseudo import _csv_files
from workflow.graph_replay import load_graph_submission


def notes_metadata(workdir: Path) -> tuple[int, int, int] | None:
    """Observe a non-empty note without opening or forwarding worker-authored text."""
    try:
        info = (workdir / "pipeline_notes.md").lstat()
    except OSError:
        return None
    if not stat.S_ISREG(info.st_mode) or not info.st_size or info.st_nlink != 1:
        return None
    return info.st_ino, info.st_size, info.st_mtime_ns


def _digest(path: Path) -> bytes:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").digest()


def _table_changes(before: dict, after: dict) -> dict:
    names = before.keys() | after.keys()
    return {"total": len(names), "changed": sum(before.get(k) != after.get(k) for k in names)}


@dataclass(frozen=True)
class PipelineSnapshot:
    """One in-memory fingerprint per file. No hashes or raw table names go to the worker."""

    repair: tuple[str, bytes]
    convert: tuple[str, bytes]
    other: dict[str, bytes]
    repaired: dict[str, bytes]
    targets: dict[str, bytes]
    weights: str

    @classmethod
    def capture(cls, code: Path, validation: Path, weights: str) -> PipelineSnapshot | None:
        try:
            submission = load_graph_submission(code)
            repair, convert = submission.repair_argv[1], submission.convert_argv[1]
            files = {name: _digest(code / name) for name in (*submission.code_files, "graph_submission.json")}
            others = {k: v for k, v in files.items() if k not in (repair, convert)}
            return cls((repair, files[repair]), (convert, files[convert]), others,
                       {k: _digest(p) for k, p in _csv_files(validation / "repaired").items()},
                       {k: _digest(p) for k, p in _csv_files(validation / "result").items()}, weights)
        except (OSError, ValueError):
            # An optional content comparison may not invalidate a scored submission.
            return None

    def changes_since(self, before: PipelineSnapshot) -> dict:
        return dict(repair_script=self.repair != before.repair, convert_script=self.convert != before.convert,
                    other_files=self.other != before.other, weights=self.weights != before.weights,
                    repaired=_table_changes(before.repaired, self.repaired),
                    targets=_table_changes(before.targets, self.targets))


def _table_keys(rows):
    # Reference order is fixed across evaluations. Keep homonymous tables distinct
    # without exposing the private relative paths of the Val reference directory.
    seen = Counter()
    for row in rows:
        name = row["filename"]
        seen[name] += 1
        yield (name, seen[name])


@dataclass
class _ScoredRound:
    index: int
    score: float
    train_score: float
    tables: dict[tuple[str, int], float]
    snapshot: PipelineSnapshot | None


class RoundProgress:
    """Compare consecutive scored results shown to this worker, never the running best."""

    def __init__(self):
        self._last: _ScoredRound | None = None

    def record(self, feedback: dict, *, stale: int, self_checks: int,
               snapshot: PipelineSnapshot | None = None) -> None:
        if feedback.get("pipeline_status") == "INVALID":
            return
        rows = feedback["files"]
        scores = {key: row["file_score"] for key, row in zip(_table_keys(rows), rows, strict=True)}
        current = _ScoredRound(feedback["round"], feedback["current_score"], feedback["train_score"], scores, snapshot)
        previous = self._last
        stats = dict(previous_round=None, previous_score=None, score_delta=None, train_score_delta=None,
                     table_counts=None, changes=None, stale_rounds=stale, self_checks=self_checks)
        if previous is not None:
            stats.update(previous_round=previous.index, previous_score=previous.score,
                         score_delta=round(current.score - previous.score, 6),
                         train_score_delta=round(current.train_score - previous.train_score, 6))
            if snapshot is not None and previous.snapshot is not None:
                stats["changes"] = snapshot.changes_since(previous.snapshot)
            if scores.keys() == previous.tables.keys():
                counts = dict(improved=0, declined=0, unchanged=0)
                for key, row in zip(scores, rows, strict=True):
                    delta = round(scores[key] - previous.tables[key], 6)
                    row["score_delta"] = delta
                    counts["improved" if delta > 0 else "declined" if delta < 0 else "unchanged"] += 1
                stats["table_counts"] = counts
        feedback["progress"] = stats
        self._last = current


def _describe_changes(changes: dict | None) -> list[str]:
    if changes is None:
        return ["文件对比不可用。"]
    labels = [("repair_script", "修复脚本"), ("convert_script", "转换脚本"),
              ("other_files", "其他文件或配置"), ("weights", "图权重")]
    lines = ["，".join(name + ("有变化" if changes[key] else "未变") for key, name in labels) + "。"]
    raw, out = changes["repaired"], changes["targets"]
    lines.append(f"按文件字节比较，Val 修复表有 {raw['changed']}/{raw['total']} 张变化，"
                 f"目标表有 {out['changed']}/{out['total']} 张变化。")
    if out["changed"] == 0:
        lines.append("目标表未变。请在 Train 追踪规则命中和字段流向，核查转换逻辑，再决定是否改动。")
    return lines


def _hint(row: dict) -> str:
    metrics = row["score_components"]
    if metrics["schema_f1"] is not None and metrics["schema_f1"] < 1:
        return "检查文件、列名和列序"
    if row["result_rows"] != row["gold_rows"]:
        return "先核查队列范围、时间边界、跨表关联和重复处理"
    if metrics["key_structure_f1"] is None:
        return "在 Train 上核查记录对齐与字段映射"
    if metrics["key_structure_f1"] < 1:
        return "行数相同也可能对应不同记录，核查关联、重复及键字段的值与格式"
    return "核查字段映射、单位、缺失值和标准化"


def _f1(value: float | None) -> str:
    return "未生成" if value is None else f"{value:.3f}"


def round_summary(feedback: dict) -> str:
    """Render only public numbers and labels. No worker text or private report fields."""
    if not feedback:
        return ""
    title = f"## 第 {feedback['round']} 轮清洗反馈"
    if feedback.get("pipeline_status") == "INVALID":
        return f"{title}\n\n提交无效，本轮未评分。先排查执行或结构问题，再做 Train 自检。\n"
    stats = feedback["progress"]
    lines = [title, "", f"Val 综合分 {feedback['current_score']:.6f}，Train {feedback['train_score']:.6f}，"
             f"主动自检 {stats['self_checks']} 次。"]
    if feedback.get("error_metrics_scope") == "final":
        for key, title in (("error_detection", "检测"), ("error_repair", "修复")):
            rates = feedback[key]
            lines.append(f"final {title} P / R / F1 为 " +
                         " / ".join(_f1(rates[name]) for name in ("precision", "recall", "f1")) + "。")
    if stats["previous_round"] is None:
        lines.append("首次有效评分，无对照。")
    else:
        lines.append(f"与第 {stats['previous_round']} 轮（{stats['previous_score']:.6f}）相比，"
                     f"Val 综合分变化 {stats['score_delta']:+.6f}，Train 变化 {stats['train_score_delta']:+.6f}。")
        counts = stats["table_counts"]
        if counts is not None:
            lines.append(f"分表得分上升 {counts['improved']} 张，下降 {counts['declined']} 张，"
                         f"持平 {counts['unchanged']} 张。")
        lines.extend(_describe_changes(stats["changes"]))
    if stats["stale_rounds"]:
        lines.append(f"连续 {stats['stale_rounds']} 轮有效评分未刷新最佳分。")
    train = feedback["train"]["files"]
    weak = sorted((row for row in feedback["files"] if row["file_score"] < 1), key=lambda r: r["file_score"])
    focus = weak[:3]
    # A new regression in an otherwise strong table should still be visible.
    worst_drop = min(weak, key=lambda row: row.get("score_delta", 0), default=None)
    if worst_drop and worst_drop.get("score_delta", 0) < 0 and worst_drop not in focus:
        focus.append(worst_drop)
    if focus:
        lines.extend(["", "优先在 Train 核验以下假设，分别检查修复和转换。", ""])
    for row in focus:
        name = row["filename"]
        matches = [t for t in train if Path(t["file"]).name == name]
        detail = ""
        if len(matches) == 1:
            t = matches[0]
            detail = f"Train 键匹配 {t['matched_key_rows']}/{t['reference_rows']}，整行一致 {t['exact_rows']}。"
        change = f"（{row['score_delta']:+.6f}）" if "score_delta" in row else ""
        metrics = row["score_components"]
        lines.append(f"- {name} 得分 {row['file_score']:.6f}{change}，Val 输出 {row['result_rows']} 行，"
                     f"参考 {row['gold_rows']} 行。结构 F1 {_f1(metrics['schema_f1'])}，"
                     f"键 F1 {_f1(metrics['key_structure_f1'])}，对齐单元格 F1 {_f1(metrics['row_aligned_cell_f1'])}，"
                     f"整行 F1 {_f1(metrics['exact_row_f1'])}。"
                     f"{detail}{_hint(row)}。")
    return "\n".join(lines) + "\n"
