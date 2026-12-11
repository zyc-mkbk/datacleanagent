"""Run a synthetic task through the real worker, scoring, freeze and gold-free replay."""
import csv
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import shlex
import threading

import pytest

from newdata import prompt_templates
from newdata.__main__ import main


pytestmark = pytest.mark.skipif(os.environ.get("DCA_LIVE_SANDBOX_TEST") != "1",
                                reason="需要 macOS sandbox-exec 和 py311agent2；使用本地模拟模型")


CLEAN = """import csv, sys
from pathlib import Path
source, dest = map(Path, sys.argv[1:])
dest.mkdir(parents=True, exist_ok=True)
with (source/'codes.csv').open(newline='') as src, (dest/'codes.csv').open('w', newline='') as out:
    reader = csv.DictReader(src)
    writer = csv.DictWriter(out, fieldnames=reader.fieldnames)
    writer.writeheader()
    for row in reader:
        row['code'] = row['code'].upper()
        writer.writerow(row)
"""


@pytest.mark.parametrize("template_id", ["correction_v1", "comprehensive_v1"])
def test_five_inputs_to_unscored_package(tmp_path, monkeypatch, capsys, template_id):
    root = tmp_path.resolve()
    paths = {k: root / k for k in ("train_raw", "train_reference", "val_raw", "val_reference", "test_raw")}
    for key, folder in paths.items():
        folder.mkdir()
        value = {"train_raw":"ab", "train_reference":"AB", "val_raw":"cd", "val_reference":"CD",
                 "test_raw":"xy"}[key]
        (folder / "codes.csv").write_text(f"id,code\n1,{value}\n")
    submission = dict(schema_version=1, result_root="result",
                      replay={"argv":["python", "{workdir}/clean.py", "{raw_root}", "{output_dir}"]})
    command = "\n".join([
        "set -eu",
        "cat > clean.py <<'EOF_PY'", CLEAN, "EOF_PY",
        "cat > submission.json <<'EOF_JSON'", json.dumps(submission), "EOF_JSON",
        "echo '{}' > train_analysis.json",
        "python clean.py " + shlex.quote(str(paths["val_raw"])) + " result",
    ])
    requests = []

    class MockModel(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(req)
            if len(requests) > 6:
                self.send_error(400)
                return
            chunks = []
            if len(requests) == 1:
                chunks.extend([({"role":"assistant", "tool_calls":[{"index":0, "type":"function",
                                "id":"tool-1", "function":{"name":"Bash",
                                "arguments":json.dumps({"command":command})}}]}, None), ({}, "tool_calls")])
            else:
                chunks.extend([({"role":"assistant","content":"Validation package ready."}, None), ({}, "stop")])
            events = []
            for delta, finish in chunks:
                events.append("data: " + json.dumps(dict(id="chat-test", model="fixture-model",
                    object="chat.completion.chunk", created=1,
                    choices=[dict(index=0, delta=delta, finish_reason=finish)])))
            body = ("\n\n".join([*events, "data: [DONE]"]) + "\n\n").encode()
            self.send_response(200)
            self.send_header("Content-type","text/event-stream")
            self.send_header("Content-length",str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    with ThreadingHTTPServer(("127.0.0.1",0),MockModel) as provider:
        threading.Thread(target=provider.serve_forever,daemon=True).start()
        monkeypatch.setenv("DCA_CUSTOM_MODEL", "1")
        monkeypatch.setenv("DCA_SKIP_LOCAL_MODEL_CONFIG", "1")
        monkeypatch.setenv("OPENAI_API_KEYS_JSON", '["fixture-only"]')
        monkeypatch.setenv("OPENAI_API_BASE", f"http://127.0.0.1:{provider.server_port}/v1")
        monkeypatch.setenv("MODEL_NAME", "fixture-model")
        inputs = [v for k, path in paths.items() for v in ('--' + k.replace('_', '-'), str(path))]
        key_file = root / 'keys.json'
        key_file.write_text(json.dumps({'codes.csv': ['id']}))
        instructions = '根据 train 对照清洗 code。'
        assert main(['inspect', *inputs]) == 0
        assert json.loads(capsys.readouterr().out)['tables'] == [{'name': 'codes.csv', 'columns': ['id', 'code']}]
        assert main(['register', *inputs, '--state', str(root / 'registry'), '--name', '合成清洗测试',
                     '--keys', str(key_file), '--template', template_id, '--instructions', instructions]) == 0
        spec = json.loads(capsys.readouterr().out)['spec_path']
        validation = root / 'validation'
        common = ['--spec', spec, '--validation-experiment', str(validation)]
        try:
            assert main(['validate', *common]) == 0, (len(requests), validation)
        finally:
            provider.shutdown()
    validated = json.loads((validation / 'host/run_report.json').read_text())
    assert validated['best_score'] == validated['reproducible_score'] == 1
    # Archive all development splits and remove the simulated model before application.
    for key, folder in paths.items():
        if key != 'test_raw':
            folder.rename(root / ('archived_' + key))
    host = root / 'applied/host'
    assert main(['apply', *common, '--test-experiment', str(host.parent)]) == 0
    report = json.loads((host / 'run_report.json').read_text())
    assert report['scored'] is False and report['score'] is None and report['test_execution_count'] == 1
    assert report['schema_checked'] and report['output_file_count'] == 1
    package = Path(report['result_package'])
    with (package / "codes.csv").open() as f:
        assert list(csv.DictReader(f)) == [{"id":"1","code":"XY"}]
    assert not (package.parent / "score_report.json").exists()
    assert (paths["test_raw"] / "codes.csv").read_text().endswith("1,xy\n")
    assert requests and all(req["model"] == "fixture-model" for req in requests)
    template = prompt_templates.select_template(template_id)
    for req in requests:
        messages = req["messages"]
        system = json.dumps([m["content"] for m in messages if m["role"] == "system"], ensure_ascii=False)
        assert template.system_prompt.splitlines()[0] in system
        assert instructions not in system
        assert template.user_example not in json.dumps(messages, ensure_ascii=False)
    first_user = [m["content"] for m in requests[0]["messages"] if m["role"] == "user"]
    assert instructions in json.dumps(first_user, ensure_ascii=False)
    assert template.system_prompt.splitlines()[0] not in json.dumps(first_user, ensure_ascii=False)
    assert str(paths["test_raw"]) not in json.dumps(requests)
    assert str(paths["val_reference"]) not in json.dumps(requests)
