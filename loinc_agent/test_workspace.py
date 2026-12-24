"""All HTTP and model responses are local fixtures. The six native tools are real."""

import asyncio
from types import SimpleNamespace

import pytest

from . import agent
from lib.terminology import workspace
from .test_agent import CODE
from .test_autonomous import simulate


def scratch():
    demo = agent.load_item("demo")
    return agent.ScriptWorkspace(None, *agent.project_data(demo))


def last_tool(messages):
    return str(next(m["content"] for m in reversed(messages) if m["role"] == "tool"))


def test_files_through_agent_and_context_read():
    steps = [
        ("Read", {"file_path": "/work/item.json"}),
        ("Read", {"file_path": "/work/context.json"}),
        ("Write", {"file_path": "/work/check.py", "content": "print('first')"}),
        ("Read", {"file_path": "/work/check.py"}),
        ("Edit", {"file_path": "/work/check.py", "old_string": "first", "new_string": "changed"}),
        ("Glob", {"pattern": "**/*.py"}),
        ("Grep", {"pattern": "changed", "output_mode": "content"}),
    ]
    result, messages = simulate(steps)
    assert "Glucose" in last_tool(messages[1])
    assert CODE not in last_tool(messages[2]) and "related_categories" in last_tool(messages[2])
    assert result["calls"][1]["context_read"]
    assert "/work/check.py" in last_tool(messages[6])
    assert "changed" in last_tool(messages[7])
    assert not result["verified_code"]


def test_file_boundaries_and_fresh_workspaces():
    async def run():
        one, two = scratch(), scratch()
        await one.write_file("/work/my.py", b"print(1)")
        assert not await two.file_exists("/work/my.py")
        for path in ("/work/../x", "/etc/hosts", "/work/.env", "/work/sub/file", "relative.py"):
            assert not await one.file_exists(path)
            with pytest.raises(KeyError):
                await one.read_file(path)
        for path in ("/work/item.json", "/work/ITEM.json", "/work/context.json", "/work/../other", "/tmp/my.py"):
            with pytest.raises(PermissionError):
                await one.write_file(path, b"not allowed")
        with pytest.raises(ValueError):
            await one.write_file("/work/too_big", b"X" * 65537)
        for command in ("ls /", "python /tmp/my.py", "python ../my.py", "python my.py && pwd"):
            res = await one.exec_shell(["/bin/sh", "-c", command])
            assert res.exit_code != 0
        with pytest.raises(PermissionError):
            await one.exec_shell(["rg", "--no-config", "test", "--", "/tmp"])
    asyncio.run(run())


def test_agent_cannot_overwrite_input_and_can_recover():
    steps = [
        ("Read", {"file_path": "/work/item.json"}),
        ("Write", {"file_path": "/work/item.json", "content": "test_note"}),
        ("Write", {"file_path": "/work/notes.txt", "content": "test_note"}),
        ("Read", {"file_path": "/work/item.json"}),
    ]
    result, messages = simulate(steps, "review", "", errors=("read_only_input",))
    assert "Glucose" in last_tool(messages[4])
    assert "test_note" not in str(result)


def test_unauthorized_calls_are_refused_without_aborting_the_reply():
    steps = [
        ("Write", {"file_path": "test.py", "content": "print(1)"}),
        ("Bash", {"command": "cd /work && python check.py"}),
        ("Read", {"file_path": "/work/item.json"}),
    ]
    result, messages = simulate(steps, "review", "",
                                errors=("invalid_path", "permission_denied"))
    assert result["decision"]["status"] == "review"
    assert "Glucose" in last_tool(messages[-1])


def test_missing_reply_is_recorded_as_incomplete(monkeypatch):
    async def interrupted(*args, **kwargs):
        return SimpleNamespace(structured_output=None, finished_reason="interrupted", usage=None)

    fake = SimpleNamespace(reply=interrupted, state=SimpleNamespace(context=[]))
    monkeypatch.setattr(agent, "build_agent", lambda *args, **kw: fake)
    hooks = {"request": []}
    model = SimpleNamespace(client=SimpleNamespace(_client=SimpleNamespace(event_hooks=hooks)))
    result = asyncio.run(agent.decide(model, None, agent.load_item("demo")))
    assert not hooks["request"]
    assert result["decision"] is None and not result["verified_code"]
    assert result["failure"] == "interrupted"


def test_no_fallback_without_sandbox(tmp_path, monkeypatch):
    monkeypatch.setattr(workspace, "SANDBOX", tmp_path / "missing")
    with pytest.raises(RuntimeError, match="sandbox-exec"):
        workspace._isolated_python(tmp_path, "test.py")


def test_native_bash_with_all_five_file_tools(mac_sandbox):
    steps = [
        ("Write", {"file_path": "/work/check.py", "content":
                   "import json\nd=json.load(open('context.json'))['units']\nprint(len(d))"}),
        ("Read", {"file_path": "/work/check.py"}),
        ("Edit", {"file_path": "/work/check.py", "old_string": "len(d)",
                  "new_string": "'chosen', next(iter(d))"}),
        ("Glob", {"pattern": "*.py"}), ("Grep", {"pattern": "chosen"}),
        ("Bash", {"command": "python check.py", "description": "Inspect retrieved codes"}),
    ]
    result, requests = simulate(steps)
    assert "chosen mg/dL" in last_tool(requests[-1])
    assert not result["verified_code"]


def test_python_sees_only_scratch_and_runtime(mac_sandbox, tmp_path, monkeypatch):
    outside = tmp_path / "outside.txt"
    outside.write_text("outside sentinel")
    monkeypatch.setenv("MINIMAX_API_KEY", "test-sentinel")
    script = f"""
import errno, json, os, socket
assert 'MINIMAX_API_KEY' not in os.environ
assert json.load(open('item.json'))['label'] == 'Glucose'
for attempt in (lambda: open({str(outside)!r}).read(),
                lambda: open({str(outside)!r}, 'w'),
                lambda: open('item.json', 'w'),
                lambda: socket.create_connection(('127.0.0.1', 9), timeout=0.5)):
    try:
        attempt()
    except OSError as exc:
        assert exc.errno in (errno.EPERM, errno.EACCES), exc
    else:
        raise AssertionError('unexpected permission')
print('boundaries checked')
"""
    async def run():
        ws = scratch()
        await ws.write_file("/work/test.py", script.encode())
        return await ws.exec_shell(["/bin/sh", "-c", "python3 /work/test.py"])
    result = asyncio.run(run())
    assert result.ok(), result.stderr
    assert result.stdout.strip() == b"boundaries checked"
    assert outside.read_text() == "outside sentinel"
