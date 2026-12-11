import asyncio
import json
from pathlib import Path

import pytest

from agent.worker_client import JsonlWorkerClient
from newdata import pipeline as live


def registered(tmp_path, table="names.csv"):
    spec = {}
    for area in live.INPUTS:
        directory = tmp_path / "inputs" / Path(*area.split("_"))
        directory.mkdir(parents=True)
        spec[area] = str(directory)
    for key, content in {"train_raw":"1,alice", "train_reference":"1,ALICE", "val_raw":"2,bob",
                         "val_reference":"2,BOB", "test_raw":"3,carol"}.items():
        (Path(spec[key]) / table).write_text("id,name\n" + content + "\n")
    state = tmp_path / "registered"
    state.mkdir()
    manifest = state / "evaluation.json"
    manifest.write_text(json.dumps({"schema_version":1, "include_reference_csv": True, "files":{table:{"key_columns":["id"]}}}))
    ds = state / "dataset.json"
    ds.write_text("{}")
    return dict(spec, tables=[{"name":table, "columns":["id","name"]}],
                name="names", instructions="", prompt_template_id="correction_v1", dataset_manifest=str(ds), evaluation_manifest=str(manifest))


@pytest.mark.parametrize("table", ["names.csv", "reference.csv"])
def test_actual_sandbox_validation_and_unscored_apply(tmp_path, monkeypatch, table):
    spec = registered(tmp_path, table)
    val, applied = tmp_path / "val-run", tmp_path / "apply-run"
    live.check_inputs(spec, val, tmp_path / "registered/spec.json")
    monkeypatch.setenv("OPENAI_API_KEYS_JSON", '["fixture-only"]')
    # Replace only the model turn. Real sandbox probe, validation scorer, isolated validation
    # replay, freezing, and the final network-disabled process all run normally.
    async def noop(self):
        pass

    async def scripted_turn(self, prompt):
        assert spec["test_raw"] not in prompt and spec["val_reference"] not in prompt
        workdir = val / "agent_workdir"
        (workdir / "pipeline.py").write_text(
            "from pathlib import Path\nimport sys\nraw,out = map(Path, sys.argv[1:])\n"
            f"out.mkdir()\nrows=(raw/{table!r}).read_text().splitlines()\n"
            f"(out/{table!r}).write_text(rows[0]+'\\n'+'\\n'.join(s.upper() for s in rows[1:])+'\\n')\n"
        )
        (workdir / "submission.json").write_text(json.dumps(dict(schema_version=1, result_root="result",
            replay={"argv":["python", "pipeline.py", "{raw_root}", "{output_dir}"]})))
        (workdir / "result").mkdir()
        (workdir / "result" / table).write_text("id,name\n2,BOB\n")
        return {}

    monkeypatch.setattr(JsonlWorkerClient, "start", noop)
    monkeypatch.setattr(JsonlWorkerClient, "run_turn", scripted_turn)
    assert asyncio.run(live.validate(spec, val))
    assert not (Path(spec["val_raw"]).parent / "keys.csv").exists()
    assert asyncio.run(live.apply(spec, val, applied))
    host = applied / "host"
    report = json.loads((host / "run_report.json").read_text())
    assert report["score"] is None and report["scored"] is False and report["test_execution_count"] == 1
    assert report["output_file_count"] == 1
    assert (host / "test_result_package" / table).read_text() == "id,name\n3,CAROL\n"
    assert not (host / "score_report.json").exists()
    assert not (host / "scoring_started.json").exists()
    assert not (host / ".pending_result").exists()
    assert not list((host / "replay_runtime").iterdir())
    assert (Path(spec["test_raw"]) / table).read_text() == "id,name\n3,carol\n"
    with pytest.raises(ValueError, match="不匹配"):
        asyncio.run(live.apply(dict(spec,name="other"), val, tmp_path / "other"))
    (val / "host/reproducible_snapshot/pipeline.py").write_text("# mutated")
    with pytest.raises(ValueError, match="指纹"):
        asyncio.run(live.apply(spec, val, tmp_path / "changed"))
    assert not (tmp_path / "changed/host/test_started.json").exists()


def test_output_shape_streaming_and_isolation(tmp_path):
    spec = registered(tmp_path)
    with pytest.raises(ValueError):
        live.check_inputs(dict(spec, test_raw=spec["val_raw"]), tmp_path / "exp", tmp_path / "spec.json")
    with pytest.raises(ValueError):
        live.check_inputs(spec, Path(spec["train_reference"]) / "exp", tmp_path / "spec.json")
    package = tmp_path / "output"
    package.mkdir()
    for text in ("", "id,wrong\n", "id,name\n1,2,3\n", 'id,name\n"unterminated'):
        (package / "names.csv").write_text(text)
        with pytest.raises((ValueError, live.csv.Error)):
            live.check_output(package, spec["tables"])
    (package / "names.csv").write_text('id,name\n1,"quoted, field"\n')
    assert live.check_output(package, spec["tables"])[0] == 1
    (package / "extra.csv").write_text("x\n")
    with pytest.raises(ValueError, match="表清单"):
        live.check_output(package, spec["tables"])
