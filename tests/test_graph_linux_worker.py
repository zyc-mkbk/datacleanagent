"""Linux Worker registration and replay isolation with synthetic files."""
import asyncio
import json
from pathlib import Path
import socket
import subprocess
import sys
import tempfile
import unittest

def check_worker(tmp_path):
    from agent.graph_linux_worker import build_linux_graph_worker_launch
    from agent.linux_graph_sandbox import worker_command
    from agent.runtime import AGENTSCOPE_VERSION
    from agent.worker_client import JsonlWorkerClient, SandboxedWorkerConfig

    project = Path(__file__).resolve().parents[1]
    public = [tmp_path / x for x in ("train/raw", "train/reference", "validation/raw")]
    for root in public:
        root.mkdir(parents=True)
        (root / "data.csv").write_text("value\nsynthetic\n")
    hidden = tmp_path / "validation/reference/only-private"
    hidden.parent.mkdir()
    hidden.write_text("synthetic-private")
    workdir = tmp_path / "experiment/worker"
    cfg = SandboxedWorkerConfig(project, workdir, tmp_path / "experiment/host/runtime", tuple(public),
                                (project / "skills",), 1, {"OPENAI_API_KEYS_JSON": '["local-test-placeholder"]',
                                "OPENAI_API_BASE": "http://127.0.0.1:9/v1", "MODEL_NAME": "MiniMax-M3"})
    launch = build_linux_graph_worker_launch(cfg)
    async def register():
        worker = JsonlWorkerClient(command=launch.command, cwd=workdir, env=launch.env, startup_timeout=180)
        try:
            await worker.start()
            await worker.clear_file_cache()
        finally:
            await worker.close()
    asyncio.run(register())
    manifest, = workdir.glob(".agent_runs/*/run_manifest.json")
    registered = json.loads(manifest.read_bytes())
    assert registered["agentscope_version"] == AGENTSCOPE_VERSION
    assert {"Skill", "reset_tools", "TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}.issubset(registered["tools"])
    assert len(registered["optional_tool_groups"]["literature"]) == 20
    mounts = json.loads(launch.profile_path.read_bytes())
    # Separately inspect precisely the same allowlisted mounts as the initialized
    # Worker. Connectivity is checked only against an ephemeral loopback listener.
    with socket.socket() as server:
        server.bind(("127.0.0.1", 0))
        server.listen(1)
        probe = """
import asyncio, errno, pathlib, socket, sys
from agentscope.tool import Grep
from agent.runtime import build_toolkit
from lib.reliable_local_backend import ReliableLocalBackend
public, hidden, protected, workdir = map(pathlib.Path, sys.argv[1:5])
assert public.read_text().startswith('value')
assert not hidden.exists() and not protected.exists()
grep = asyncio.run(Grep(backend=ReliableLocalBackend()).call("synthetic", path=str(public), output_mode="content"))
assert any(line.endswith("2:synthetic") for line in grep.content[0].text.splitlines()), grep.content[0].text
skills = pathlib.Path(sys.argv[6])
instructions = asyncio.run(build_toolkit(workdir, skill_dirs=(skills,)).get_skill_instructions())
names = [path.parent.name for path in skills.glob("*/SKILL.md")]
assert len(names) == 4 and all(name in instructions for name in names)
try:
    public.write_text('changed')
except OSError as exc:
    assert exc.errno in (errno.EACCES, errno.EROFS, errno.EPERM)
else:
    raise AssertionError('read-only input became writable')
(workdir / 'probe').write_text('writable')
with socket.create_connection(('127.0.0.1', int(sys.argv[5])), timeout=3): pass
"""
        args = [sys.executable, "-c", probe, public[0] / "data.csv", hidden,
                project / "workflow/graph_capacity.py", workdir, server.getsockname()[1], project / "skills"]
        cmd = worker_command(args, cwd=workdir, read_roots=mounts["read_only"], write_roots=mounts["writable"])
        subprocess.run(cmd, check=True, cwd=workdir, env=launch.env, timeout=30)
    assert hidden.read_text() == "synthetic-private" and (workdir / "probe").read_text() == "writable"


def check_stages(tmp_path):
    from workflow.graph_replay import execute_stage

    code, raw = tmp_path / "code", tmp_path / "public"
    code.mkdir()
    raw.mkdir()
    (raw / "table.csv").write_text("value\nclean\n")
    hidden = tmp_path / "host-private"
    hidden.write_text("synthetic-private")
    script = """import os, pathlib, shutil, socket, sys
raw, output = map(pathlib.Path, sys.argv[1:])
assert not pathlib.Path(HIDDEN).exists()
try:
    socket.socket()
except PermissionError:
    pass
else:
    raise AssertionError("network socket opened from offline stage")
shutil.copytree(raw, output)
if "GRAPH_REVIEW_PATH" in os.environ:
    pathlib.Path(os.environ["GRAPH_REVIEW_PATH"]).write_text("table,decision\\n")
""".replace("HIDDEN", repr(str(hidden)))
    (code / "stage.py").write_text(script)
    predictions = tmp_path / "predictions.csv"
    predictions.write_text("synthetic\n")
    target = tmp_path / "repaired"
    review = tmp_path / "review.csv"
    for source, destination, log, reviews in [(raw, target, "repair", review),
                                               (target, tmp_path / "converted", "convert", None)]:
        asyncio.run(execute_stage(workdir=code, argv=("python", "stage.py", "{raw_root}", "{output_dir}"),
                                  raw_root=source, predictions=predictions, output_dir=destination,
                                  runtime_dir=tmp_path / log, review_path=reviews, timeout_seconds=30))
    assert review.read_text() == "table,decision\n"
    assert (tmp_path / "converted/table.csv").read_bytes() == (raw / "table.csv").read_bytes()


@unittest.skipUnless(sys.platform == "linux", "requires Linux bubblewrap")
class TestLinuxGraphWorker(unittest.TestCase):
    def test_real_worker_registers_tools_and_keeps_host_private(self):
        with tempfile.TemporaryDirectory() as tmp:
            check_worker(Path(tmp))

    def test_linux_repair_and_convert_are_offline(self):
        with tempfile.TemporaryDirectory() as tmp:
            check_stages(Path(tmp))


if __name__ == "__main__":
    unittest.main()
