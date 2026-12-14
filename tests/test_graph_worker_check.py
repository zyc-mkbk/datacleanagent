"""Train-only RPC with real AgentScope tool calls, synthetic feedback and no provider."""
import asyncio
import io
import json
import os
from pathlib import Path
import sys

import pytest

from agent.runtime import build_toolkit
from agent.worker import serve_worker
from agent.worker_client import JsonlWorkerClient


def worker(tmp_path, program, callback=None, **options):
    env = {
        "DCA_SKIP_LOCAL_MODEL_CONFIG": "1",
        "PYTHONPATH": str(Path(__file__).resolve().parents[1]),
        "PATH": os.defpath,
    }
    return JsonlWorkerClient(command=[sys.executable, "-B", "-u", "-c", program], cwd=tmp_path,
                             env=env, train_self_check=callback, **options)


# Same JSONL endpoints as the actual worker. Replace only the model-driven runtime.
SYNTHETIC_WORKER = """
import asyncio, json
from agentscope.message import ToolCallBlock
from agentscope.state import AgentState
from agent.runtime import build_toolkit
from agent.worker import serve_worker

class Runtime:
    async def initialize(self):
        self.tools = build_toolkit(".", train_self_check=self.train_self_check)
    async def run_turn(self, prompt):
        results = []
        state = AgentState()
        for i, args in enumerate(json.loads(prompt)):
            block = ToolCallBlock(id=f"check{i}", name="train_self_check", input=json.dumps(args))
            async for response in self.tools.call_tool(block, state):
                pass
            results.append([response.state.value, response.content[0].text])
        return {"results":results}
    async def close(self):
        pass

asyncio.run(serve_worker(Runtime()))
"""


def test_graph_check_is_opt_in_and_has_no_path_argument(tmp_path):
    async def exercise():
        ordinary = build_toolkit(tmp_path)
        assert "train_self_check" not in {s["function"]["name"] for s in await ordinary.get_tool_schemas()}
        calls = []

        async def callback():
            calls.append(1)
            return {"train_score": 0.98, "sequence": len(calls)}

        toolkit = build_toolkit(tmp_path, train_self_check=callback)
        schema, = (s["function"] for s in await toolkit.get_tool_schemas()
                   if s["function"]["name"] == "train_self_check")
        assert schema["parameters"]["properties"] == {}
        assert schema["parameters"]["additionalProperties"] is False
        client = worker(tmp_path, SYNTHETIC_WORKER, callback)
        await client.start()
        try:
            invalid = await client.run_turn('[{"path": "validation/reference"}]')
            assert invalid["results"][0][0] == "error" and not calls
            for expected in ([1, 2, 3], [4]):
                r = await asyncio.wait_for(client.run_turn(json.dumps([{}] * len(expected))), 10)
                assert all(status == "success" for status, _ in r["results"])
                assert [json.loads(text)["sequence"] for _, text in r["results"]] == expected
        finally:
            await client.close()
        assert len(calls) == 4 and client.process is None

    asyncio.run(exercise())


def test_check_timeout_and_error_are_sanitized_and_recoverable(tmp_path):
    async def exercise():
        steps = iter(("timeout", "error", "good"))

        async def callback():
            step = next(steps)
            if step == "timeout":
                await asyncio.sleep(30)
            if step == "error":
                raise ValueError("PRIVATE_DATA_DO_NOT_ECHO")
            return {"structure_passed": True}

        client = worker(tmp_path, SYNTHETIC_WORKER, callback, train_self_check_timeout=0.1)
        await client.start()
        try:
            result = await asyncio.wait_for(client.run_turn("[{},{},{}]"), 10)
            assert "PRIVATE_DATA_DO_NOT_ECHO" not in str(result)
            assert [status for status, _ in result["results"]] == ["error", "error", "success"]
            assert json.loads(result["results"][0][1])["status"] == "TIMEOUT"
            assert json.loads(result["results"][2][1])["structure_passed"] is True
        finally:
            await client.close()

    asyncio.run(exercise())


def test_worker_rejects_stale_host_reply(monkeypatch):
    class Runtime:
        async def initialize(self):
            pass

        async def run_turn(self, prompt):
            return await self.train_self_check()

        async def close(self):
            pass

    reader = io.StringIO('{"id":2,"command":"run_turn"}\n'
                         '{"event":"train_self_check_result","id":1,"check_id":1,"result":{"status":"OLD"}}\n'
                         '{"id":3,"command":"close"}\n')
    writer = io.StringIO()
    monkeypatch.setenv("DCA_TRAIN_SELF_CHECK", "1")
    asyncio.run(serve_worker(Runtime(), reader=reader, writer=writer))
    messages = [json.loads(line) for line in writer.getvalue().splitlines()]
    assert messages[1] == {"id": 2, "event": "train_self_check", "check_id": 1}
    assert "mismatch" in messages[2]["error"]["message"]
    assert messages[3]["result"]["status"] == "CLOSED"


@pytest.mark.parametrize("event,enabled", [
    ({"check_id": 1}, False), ({"check_id": 2}, True), ({"check_id": True}, True),
    ({"check_id": 1, "path": "private"}, True),
])
def test_host_rejects_unexpected_check_before_calling_handler(tmp_path, event, enabled):
    calls = []

    async def callback():
        calls.append(1)
        return {}

    async def exercise():
        program = """
import json,sys
print(json.dumps({"event": "ready"}))
req=json.loads(input())
print(json.dumps({"event": "train_self_check", "id":req["id"], **EXTRA}))
req=json.loads(input())
print(json.dumps({"id":req["id"], "result":{"status":"CLOSED"}}))
""".replace("EXTRA", repr(event))
        client = worker(tmp_path, program, callback if enabled else None)
        await client.start()
        try:
            with pytest.raises(RuntimeError, match="out-of-order"):
                await client.run_turn("try")
            assert not calls
        finally:
            await client.close()

    asyncio.run(exercise())


def test_interrupt_cancels_pending_host_check(tmp_path):
    async def exercise():
        started = asyncio.Event()
        cancelled = asyncio.Event()

        async def callback():
            started.set()
            try:
                await asyncio.sleep(30)
            finally:
                cancelled.set()

        client = worker(tmp_path, SYNTHETIC_WORKER, callback, shutdown_timeout=0.5)
        await client.start()
        turn = asyncio.create_task(client.run_turn("[{}]"))
        try:
            await asyncio.wait_for(started.wait(), 10)
            await client.interrupt(force=True)
            with pytest.raises(asyncio.CancelledError):
                await turn
            assert cancelled.is_set()
            assert client.process is None
        finally:
            await client.close()

    asyncio.run(exercise())
