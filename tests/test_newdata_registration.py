from concurrent.futures import ThreadPoolExecutor
import gzip
import json
import os
from pathlib import Path

import pytest

from newdata import datasets
from newdata.__main__ import main


@pytest.fixture
def payload(tmp_path):
    values = {"name": "新数据集", "instructions": "学习 train 配对，按表交付。"}
    for field in datasets.ROOTS:
        target = tmp_path / "inputs" / field
        target.mkdir(parents=True)
        values[field] = str(target)
        if field.endswith("reference"):
            directory = target / "nested"
            directory.mkdir()
            with gzip.open(directory / "features.tsv.gz", "wt", encoding="utf-8", newline="") as h:
                h.write('visit\tsubject\tvalue\nT1\tP1\tSENSITIVE_PRIVATE_CELL\n')
        else:
            (target / "events.csv").write_text("raw_key,observation\n1,example\n", encoding="utf-8")
    values["key_columns"] = {"nested/features.tsv.gz": ["visit", "subject"]}
    return values


def test_registration_is_host_local_and_replayable(tmp_path, payload):
    state = tmp_path / "state"
    inventory = datasets.inspect_inputs(payload)
    assert inventory == {"tables": [{"name": "nested/features.tsv.gz", "columns": ["visit", "subject", "value"]}]}
    before = list((tmp_path / "inputs").rglob("*"))
    with ThreadPoolExecutor(max_workers=4) as pool:
        entries = list(pool.map(lambda _: datasets.register(state, payload), range(4)))
    spec = entries[0]
    assert entries == [spec] * 4
    assert datasets.list_registered(state) == [spec]
    assert json.loads(Path(spec["spec_path"]).read_text()) == spec
    assert json.loads(Path(spec["evaluation_manifest"]).read_text()) == {
        "schema_version": 1, "include_reference_csv": True, "files": {"nested/features.tsv.gz": {"key_columns": ["visit", "subject"]}}}
    assert before == list((tmp_path / "inputs").rglob("*"))
    assert "SENSITIVE_PRIVATE_CELL" not in "".join(p.read_text() for p in state.rglob("*.json"))
    assert all(c["ok"] for c in datasets.check_inputs(spec))
    with pytest.raises(FileExistsError):
        datasets.register(state, {**payload, "instructions": "另一种清洗规则"})


@pytest.mark.parametrize("keys", [{}, {"nested/features.tsv.gz": []}, {"unknown.csv": ["visit"]},
                                  {"nested/features.tsv.gz":["visit","visit"]},
                                  {"nested/features.tsv.gz":["unknown"]}])
def test_all_val_tables_need_valid_keys(tmp_path, payload, keys):
    with pytest.raises(ValueError, match="对齐键"):
        datasets.register(tmp_path / "state", {**payload, "key_columns": keys})
    assert datasets.list_registered(tmp_path / "state") == []


def test_no_test_gold_accepted_as_extra_directory(tmp_path, payload):
    test_extra = tmp_path / "test-reference"
    test_extra.mkdir()
    with pytest.raises(ValueError):
        datasets.register(tmp_path / "state", {**payload, "test_reference": str(test_extra)})


def test_cli_inspect_and_register_five_inputs(tmp_path, capsys, payload):
    paths = [v for key in datasets.ROOTS for v in ('--' + key.replace('_', '-'), payload[key])]
    assert main(['templates']) == 0
    templates = json.loads(capsys.readouterr().out)
    assert [t['id'] for t in templates] == ['correction_v1', 'comprehensive_v1']
    assert all(t['system_prompt'] and t['user_example'] for t in templates)
    assert main(['inspect', *paths]) == 0
    assert json.loads(capsys.readouterr().out) == datasets.inspect_inputs(payload)
    key_file = tmp_path / 'keys.json'
    key_file.write_text(json.dumps(payload['key_columns']))
    for template in templates:
        args = ['register', *paths, '--state', str(tmp_path / 'state'), '--name', template['label'],
                '--template', template['id'], '--keys', str(key_file), '--instructions', payload['instructions']]
        assert main(args) == 0
        receipt = json.loads(capsys.readouterr().out)
        saved = json.loads(Path(receipt['spec_path']).read_text())
        assert saved['prompt_template_id'] == template['id'] and saved['instructions'] == payload['instructions']


def test_unsafe_and_changed_inputs_fail(tmp_path, payload):
    spec = datasets.register(tmp_path / "state", payload)
    leaking = Path(payload["train_raw"]) / "answer.csv"
    leaking.symlink_to(Path(payload["val_reference"]) / "nested/features.tsv.gz")
    assert any(not c["ok"] and "符号链接" in c["path"] for c in datasets.check_inputs(spec))
    leaking.unlink()
    os.link(Path(payload["test_raw"]) / "events.csv", leaking)
    with pytest.raises(ValueError, match="硬链接"):
        datasets.inspect_inputs(payload)
    leaking.unlink()
    nested = Path(payload["train_reference"]) / "nested"
    with pytest.raises(ValueError, match="嵌套"):
        datasets.inspect_inputs({**payload, "val_reference": str(nested)})
    (Path(payload["test_raw"]) / "events.csv").unlink()
    assert any(not c["ok"] for c in datasets.check_inputs(spec))


def test_registration_disallows_adding_run_state_under_public_split(tmp_path, payload):
    with pytest.raises(ValueError, match="状态目录"):
        datasets.register(Path(payload["train_raw"]) / "output", payload)


def test_validation_schema_change_detected(tmp_path, payload):
    spec = datasets.register(tmp_path / "state", payload)
    (Path(payload["val_reference"]) / "new.csv").write_text("id,label\n", encoding="utf-8")
    assert any(not c["ok"] and "表头已变化" in c["path"] for c in datasets.check_inputs(spec))
