"""Public Val feedback uses only completed, selected submissions."""
from __future__ import annotations

import json

from workflow.graph_progress import RoundProgress, round_summary


def scored(index, score, tables):
    files = [
        dict(filename=name, file_score=value, gold_rows=5, result_rows=5,
             score_components=dict(schema_f1=1, key_structure_f1=1,
                                   row_aligned_cell_f1=.9, exact_row_f1=.5))
        for name, value in tables
    ]
    return dict(round=index, current_score=score, train_score=.8, files=files,
                train={"files": []}, detector_updated=False)


def test_equal_total_can_hide_opposing_table_changes_across_an_invalid_round():
    history = RoundProgress()
    first = scored(1, .8, [("a.csv", .75), ("b.csv", .68), ("c.csv", .97)])
    history.record(first, stale=0, self_checks=1)
    assert first["progress"]["previous_round"] is None
    assert first["progress"]["score_delta"] is None
    invalid = dict(round=2, pipeline_status="INVALID", review_error="DO_NOT_QUOTE")
    history.record(invalid, stale=0, self_checks=1)
    assert "未评分" in round_summary(invalid) and "DO_NOT_QUOTE" not in round_summary(invalid)
    current = scored(3, .8, [("b.csv", .73), ("a.csv", .75), ("c.csv", .92)])
    current["train_score"] = .82
    history.record(current, stale=1, self_checks=2)
    stats = current["progress"]
    assert stats["previous_round"] == 1 and stats["score_delta"] == 0
    assert stats["train_score_delta"] == .02 and "Train 变化 +0.020000" in round_summary(current)
    assert stats["table_counts"] == {"improved": 1, "declined": 1, "unchanged": 1}
    assert [row["score_delta"] for row in current["files"]] == [.05, 0, -.05]
    message = round_summary(current)
    assert "第 1 轮" in message and "下降 1" in message and "持平 1" in message
    assert "-0.050000" in message and "2 次" in message


def snapshot(path, *, repair="a", convert="b", config="{}", raw="original", result="target", model="w1"):
    from workflow.graph_progress import PipelineSnapshot

    code = path / "code"
    code.mkdir(parents=True)
    (code / "graph_submission.json").write_text(json.dumps({
        "schema_version": 2,
        "code_files": ["repair.py", "convert.py", "config.json"],
        "repair": {"argv": ["python", "repair.py", "{raw_root}", "--predictions", "{predictions}", "{output_dir}"]},
        "convert": {"argv": ["python", "convert.py", "{raw_root}", "{output_dir}"]},
    }))
    (code / "repair.py").write_text(repair)
    (code / "convert.py").write_text(convert)
    (code / "config.json").write_text(config)
    validation = path / "validation"
    for name, content in [("repaired/hosp/a.csv", raw), ("repaired/icu/a.csv", "other"), ("result/a.csv", result)]:
        table = validation / name
        table.parent.mkdir(parents=True, exist_ok=True)
        table.write_text("value\n" + content + "\n")
    return PipelineSnapshot.capture(code, validation, model)


def test_changed_entry_point_and_weights_do_not_imply_changed_outputs(tmp_path):
    history = RoundProgress()
    first = scored(1, .7, [("a.csv", .7)])
    history.record(first, stale=0, self_checks=2, snapshot=snapshot(tmp_path / "r1"))
    second = scored(2, .7, [("a.csv", .7)])
    history.record(second, stale=1, self_checks=1,
                   snapshot=snapshot(tmp_path / "r2", repair="new private script", model="private hash"))
    changes = second["progress"]["changes"]
    assert changes["repair_script"] and not changes["convert_script"] and changes["weights"]
    assert not changes["other_files"]
    assert changes["repaired"] == {"changed": 0, "total": 2}
    assert changes["targets"] == {"changed": 0, "total": 1}
    summary = round_summary(second)
    assert "0/2" in summary and "0/1" in summary and "规则" in summary
    for secret in ("private", "icu/a.csv", "hosp/a.csv", str(tmp_path), "original"):
        assert secret not in json.dumps(second) + summary


def test_summary_highlights_new_regression_and_distinguishes_keys_from_field_values():
    history = RoundProgress()
    first = scored(1, .6, [("events.csv", .1), ("people.csv", .4), ("visits.csv", .5),
                             ("labs.csv", 1), ("notes.csv", 1)])
    history.record(first, stale=0, self_checks=1)
    feedback = scored(2, .58, [("visits.csv", .5), ("labs.csv", .9), ("events.csv", .1),
                               ("people.csv", .4), ("notes.csv", 1)])
    feedback["files"][2]["score_components"].update(key_structure_f1=0, row_aligned_cell_f1=0, exact_row_f1=0)
    feedback["train"]["files"] = [dict(file="icu/events.csv", reference_rows=13, result_rows=13,
                                       matched_key_rows=0, exact_rows=0)]
    history.record(feedback, stale=1, self_checks=1)
    message = round_summary(feedback)
    assert message.index("events.csv") < message.index("people.csv") < message.index("visits.csv")
    assert "键匹配 0/13" in message and "键 F1 0.000" in message
    assert "字段映射" in message and "labs.csv" in message and "notes.csv" not in message
    assert "注入" not in message and "参考答案" not in message


def test_unreadable_snapshot_is_never_reported_as_unchanged_or_used_as_a_score_gate(tmp_path):
    from workflow.graph_progress import PipelineSnapshot

    history = RoundProgress()
    history.record(scored(1, .8, [("a.csv", .8)]), stale=0, self_checks=1,
                   snapshot=snapshot(tmp_path / "r1"))
    missing = PipelineSnapshot.capture(tmp_path / "missing", tmp_path / "validation", "w2")
    row = scored(2, .81, [("a.csv", .81)])
    row["files"][0]["score_components"]["key_structure_f1"] = None
    history.record(row, stale=0, self_checks=1, snapshot=missing)
    summary = round_summary(row)
    assert row["progress"]["changes"] is None and row["progress"]["score_delta"] == .01
    assert "文件对比不可用" in summary and "键 F1 未生成" in summary and "目标表未变" not in summary
    third = scored(3, .82, [("a.csv", .82)])
    history.record(third, stale=0, self_checks=1, snapshot=snapshot(tmp_path / "r3"))
    assert third["progress"]["previous_round"] == 2 and third["progress"]["changes"] is None


def test_different_target_bytes_and_helper_config_are_visible_even_at_the_same_score(tmp_path):
    history = RoundProgress()
    history.record(scored(1, .8, [("a.csv", .8)]), stale=0, self_checks=1,
                   snapshot=snapshot(tmp_path / "one"))
    row = scored(2, .8, [("a.csv", .8)])
    history.record(row, stale=1, self_checks=1, snapshot=snapshot(tmp_path / "two", result="other", config='{"a":1}'))
    changes = row["progress"]["changes"]
    assert changes["other_files"] and not changes["repair_script"] and not changes["convert_script"]
    assert changes["targets"] == dict(changed=1, total=1)
    assert "目标表未变" not in round_summary(row)


def test_notes_check_never_follows_worker_links_or_reads_note_contents(tmp_path):
    from workflow.graph_progress import notes_metadata

    notes = tmp_path / "pipeline_notes.md"
    assert notes_metadata(tmp_path) is None
    notes.symlink_to(tmp_path / "private")
    (tmp_path / "private").write_text("never forward this")
    assert notes_metadata(tmp_path) is None
    notes.unlink()
    notes.write_text("never forward this")
    marker = notes_metadata(tmp_path)
    assert marker is not None and all(isinstance(n, int) for n in marker)
