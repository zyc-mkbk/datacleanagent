"""Deterministic weight comparisons and invalidation without any LLM or GPU."""
import asyncio
from dataclasses import replace
import hashlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from agent.graph_val_runner import GraphValidationRunner, Evaluation, _publish_predictions
from workflow.graph_selection import Combination, Detector, Selection, alarm_changes, choose_next
from workflow.graph_replay import tree_sha256


def detector(path, *labels):
    path.mkdir()
    weights = path.name.encode()
    (path / "weights.pt").write_bytes(weights)
    return Detector(path, hashlib.sha256(weights).hexdigest(), frozenset(labels), "+".join(labels))


def combination(index, model, score, flags=(1, 0), threshold=.5):
    csv = model.path.parent / f"{index}-{model.path.name}.csv"
    csv.write_text("table,raw_row_index,column,dirty_score,threshold,prediction\n" +
                   "".join(f"admissions,{i},value,{v},{threshold},{v}\n" for i, v in enumerate(flags, 1)))
    return Combination(index, model, Path("scripts"), "program", score, csv)


def stub(path):
    cfg = SimpleNamespace(experiment_dir=path, adaptation_enabled=True, target_score=1, max_rounds=20, patience=3)
    runner = GraphValidationRunner(cfg, backend=object())
    runner.initial = detector(path / "origin")
    runner._origin_hash = tree_sha256(runner.initial.path)
    return runner


def evidence(versions=(), revoked=()):
    return dict(label_ids=list(versions), revoked_ids=list(revoked), counts={}, audit={}, digest="+".join(versions))


def evaluation(pair):
    return Evaluation(pair, {}, {}, {})


@pytest.mark.parametrize("score,flags,adopt,improved", [
    (.91, (1, 0), True, True), (.89, (0, 1), False, False),
    (.9, (1, 0), False, False), (.9, (0, 1), True, False),
])
def test_selection_and_last_round_tie(tmp_path, score, flags, adopt, improved):
    runner = stub(tmp_path)
    old = combination(1, runner.initial, .90)
    new = combination(1, detector(tmp_path / "child", "a"), score, flags)
    async def adapt(*args):
        return new.detector
    async def replay(index, code, model, root):
        assert model == new.detector and code == old.code
        return evaluation(new)
    runner._adapt, runner._evaluate = adapt, replay
    record = {}
    result = asyncio.run(runner._compare(evaluation(old), evidence(["a"]), tmp_path, record))
    assert result.pair == (new if adopt else old)
    assert runner.selection.best == (new if improved else old)
    assert record["candidate_adopted"] == adopt and record["candidate_improved"] == improved
    assert record["alarm_changes"] == {"added": int(flags[1]), "removed": int(flags[1])}
    assert runner.selection.rounds == 1


def test_revocation_replays_seed_and_recomputes_stale(tmp_path):
    runner = stub(tmp_path)
    state = runner.selection
    first = combination(1, runner.initial, .9)
    fitted = detector(tmp_path / "a", "outdated")
    state.submit(first, combination(1, fitted, .95))
    state.submit(combination(2, fitted, .94))
    assert state.stale == 1
    async def replay(index, code, model, root):
        assert model == runner.initial and root.name == "fallback"
        return evaluation(combination(index, model, .91))
    runner._evaluate = replay
    current = evaluation(combination(3, fitted, .98))
    result = asyncio.run(runner._compare(current, evidence([], ["outdated"]), tmp_path, {}))
    assert result.pair == state.best and state.best.score == .91
    assert not state.valid(fitted) and state.rounds == 3 and state.stale == 0
    state.reject(result.pair)
    assert state.best == first
    assert state.valid(replace(fitted, labels=frozenset({"renewed"})))


def test_invalid_submission_does_not_use_patience(tmp_path):
    runner = stub(tmp_path)
    state = runner.selection
    state.submit(combination(1, runner.initial, .9))
    for i in range(3):
        state.submit()
        assert not state.stop(runner.config) and state.stale == i
        state.submit(combination(state.rounds + 1, runner.initial, .9))
    assert state.stop(runner.config) == "patience" and state.rounds == 7
    failed = Selection()
    for _ in range(20):
        failed.submit()
    assert failed.stop(runner.config) == "max_rounds" and failed.best is None and failed.stale == 0


@pytest.mark.parametrize("failure", ["nonfinite", "wrong_parent", "replay", "fixed"])
def test_bad_candidate_or_fixed_mode_preserves_valid_model(tmp_path, failure):
    runner = stub(tmp_path)
    runner.config.adaptation_enabled = failure != "fixed"
    old = combination(1, runner.initial, .9)
    runner.config.source_ready_timeout_seconds = 0
    runner.config.source_embedding_dir = tmp_path
    runner.config.epochs = 1
    raw = tmp_path / "raw"
    raw.mkdir()
    runner.config.validation_raw = raw
    runner._inputs = {raw: tree_sha256(raw)}
    def adapt(parent, original, repaired, labels, output, *, expected_views):
        assert failure != "fixed"
        output.mkdir()
        candidate = detector(output / "model_bundle", "v1")
        return dict(status="SUCCESS", model_bundle=candidate.path, model_sha256=candidate.sha256,
                    parent_model_sha256="other" if failure == "wrong_parent" else runner.initial.sha256,
                    verified_views=expected_views, pseudo_label_counts={}, pseudo_count=1, source_training_folds=[0, 1, 2], optimizer_steps=1, losses=[float("nan")])
    runner.backend = SimpleNamespace(adapt=adapt)
    if failure == "replay":
        async def fitted(*args):
            return detector(tmp_path / "child", "v1")
        async def broken(*args):
            raise RuntimeError("sensitive content")
        runner._adapt, runner._evaluate = fitted, broken
    snapshot = dict(evidence(["v1"]), views={}, repaired_root=raw, pseudo_cells=raw / "labels")
    record = {}
    result = asyncio.run(runner._compare(evaluation(old), snapshot, tmp_path, record))
    assert result.pair == runner.selection.best == old and len(runner.selection.scored) == 1
    assert record["adaptation_status"] == ("DISABLED" if failure == "fixed" else "CANDIDATE_FAILED")
    assert "sensitive" not in str(record)


def test_disallow_alarm_threshold_and_code_switch(tmp_path):
    old = combination(1, detector(tmp_path / "a"), .9)
    new = combination(1, detector(tmp_path / "b"), .9, threshold=.6)
    with pytest.raises(ValueError, match="threshold"):
        alarm_changes(old.predictions, new.predictions)
    with pytest.raises(ValueError, match="submissions"):
        choose_next(old, replace(new, code_hash="new"), {"added": 0, "removed": 0})


@pytest.mark.parametrize("problem", ["swap", "missing", "stale", "tamper", "symlink"])
def test_no_publication_on_invalid_split_or_model(tmp_path, problem):
    runner = stub(tmp_path)
    runner.host.mkdir()
    runner.workdir.mkdir()
    cfg = runner.config
    cfg.train_raw, cfg.validation_raw = tmp_path / "train", tmp_path / "val"
    for raw in [cfg.train_raw, cfg.validation_raw]:
        raw.mkdir()
        (raw / "a.csv").write_text("x\n1\n")
    runner._inputs = {raw: tree_sha256(raw) for raw in (cfg.train_raw, cfg.validation_raw)}
    origin = runner.initial
    def detect(raw, model, output):
        output.mkdir()
        path = output / "predictions.csv"
        path.write_text("flags")
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        sha = origin.sha256
        if raw == cfg.validation_raw:
            if problem == "missing":
                raise RuntimeError("failed Val")
            if problem == "tamper":
                path.write_text("changed")
            if problem == "stale":
                sha = "stale"
            if problem == "swap":
                raw = cfg.train_raw
        return dict(status="SUCCESS", model_sha256=sha, predictions=path, predictions_sha256=digest,
                    detection_identity=dict(raw_root=str(raw), raw_sha256=runner._inputs[raw],
                                            model_bundle_sha256=tree_sha256(origin.path)))
    runner.backend = SimpleNamespace(detect=detect)
    if problem == "symlink":
        (runner.workdir / "inputs").mkdir()
        (runner.workdir / "inputs/train").symlink_to(runner.host)
        with pytest.raises(OSError):
            _publish_predictions(runner.workdir, "train", origin.path / "weights.pt")
        assert not (runner.host / "predictions.csv").exists()
    else:
        with pytest.raises((RuntimeError, ValueError)):
            asyncio.run(runner._detections(origin, runner.host, publish=True))
        assert not (runner.workdir / "inputs").exists()


@pytest.mark.parametrize("changed", ["pseudo", "raw", "repaired"])
def test_training_rejects_a_swapped_evidence_view(tmp_path, changed):
    pytest.importorskip("torch")
    from graph.cell_adaptation import _verify_views
    paths = {key: tmp_path / key for key in ("raw", "repaired", "pseudo")}
    for key in ("raw", "repaired"):
        paths[key].mkdir()
        (paths[key] / "table.csv").write_text(key)
    paths["pseudo"].write_text("accepted labels")
    checked = {"raw": tree_sha256(paths["raw"]), "repaired": tree_sha256(paths["repaired"]),
               "pseudo": hashlib.sha256(paths["pseudo"].read_bytes()).hexdigest()}
    _verify_views(checked, **paths)
    target = paths["pseudo"] if changed == "pseudo" else paths[changed] / "table.csv"
    target.write_text("different version")
    with pytest.raises(ValueError, match="verified evidence"):
        _verify_views(checked, **paths)


def test_published_alarm_changes_follow_visible_turns_not_worker_edits(tmp_path):
    runner = stub(tmp_path)
    runner.host.mkdir()
    runner.workdir.mkdir()
    c = runner.config
    c.train_raw, c.validation_raw = tmp_path / "train", tmp_path / "val"

    def turn(index, train, val):
        root = runner.host / str(index)
        root.mkdir()
        data = {raw: {"predictions": source, "predictions_sha256": hashlib.sha256(source.read_bytes()).hexdigest()}
                for raw, source in ((c.train_raw, train), (c.validation_raw, val))}
        runner._publish_inputs(root, data)

    a = combination(1, runner.initial, 0, flags=(1, 0)).predictions
    b = combination(2, runner.initial, 0, flags=(0, 1)).predictions
    same_flags = combination(3, runner.initial, 0, flags=(0, 1)).predictions
    same_flags.write_text(same_flags.read_text().replace(",0,0.5,0", ",0.1,0.5,0"))
    turn(1, a, b)
    folder = runner.workdir / "inputs"
    train, val = (folder / split / "alarm_changes.csv" for split in ("train", "validation"))
    header = "table,raw_row_index,column,change"
    assert train.read_text().splitlines() == val.read_text().splitlines() == [header]
    assert not runner._input_changes["train"]["has_previous"]
    train.with_name("predictions.csv").write_text("stale worker data")
    val.unlink()
    val.symlink_to(b)
    previous = b.read_bytes()
    turn(2, b, a)
    assert not val.is_symlink() and previous == b.read_bytes()
    assert train.read_text().splitlines() == [header, "admissions,1,value,removed", "admissions,2,value,added"]
    assert val.read_text().splitlines() == [header, "admissions,1,value,added", "admissions,2,value,removed"]
    assert runner._input_changes["validation"] == {"has_previous": True, "added": 1, "removed": 1}
    turn(3, same_flags, a)
    assert train.read_text().splitlines() == val.read_text().splitlines() == [header]
    assert runner._input_changes["train"] == {"has_previous": True, "added": 0, "removed": 0}
    same_flags.write_text("corrupted host copy")
    with pytest.raises(ValueError, match="previously published"):
        turn(4, a, b)
    assert train.read_text().splitlines() == val.read_text().splitlines() == [header]
