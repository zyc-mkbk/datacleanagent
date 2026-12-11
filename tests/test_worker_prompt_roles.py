"""Check the trusted worker argument and benchmark default without calling a provider."""
import asyncio
import sys
from pathlib import Path

import pytest

from agent import worker
from agent.runtime import DCA_SYSTEM_PROMPT
from agent.worker_client import SandboxedWorkerConfig, build_sandboxed_worker_launch


@pytest.mark.skipif(sys.platform != "darwin", reason="worker launcher requires macOS")
@pytest.mark.parametrize("task_prompt", ["", "修复前核对证据。\n保留不能确定的值。"])
def test_worker_launch_system_prompt(tmp_path, monkeypatch, task_prompt):
    launch = build_sandboxed_worker_launch(SandboxedWorkerConfig(
        project_root=Path(__file__).resolve().parents[1],
        agent_workdir=tmp_path / "work",
        runtime_root=tmp_path / "runtime",
        public_read_roots=(),
        skill_dirs=(),
        max_iters=1,
        model_environment={},
        **({"task_system_prompt": task_prompt} if task_prompt else {}),
    ))
    worker_args = launch.command[launch.command.index("agent.worker") + 1:]
    assert any(arg.startswith("--task-system-prompt") for arg in worker_args) == bool(task_prompt)
    monkeypatch.setenv("DCA_SKIP_LOCAL_MODEL_CONFIG", "1")
    monkeypatch.setenv("OPENAI_API_KEYS_JSON", '["fixture-only"]')
    monkeypatch.setenv("OPENAI_API_KEY", "fixture-only")
    monkeypatch.setenv("OPENAI_API_BASE", "http://127.0.0.1:1/v1")
    monkeypatch.setenv("MODEL_NAME", "fixture-model")

    async def inspect_prompt(runtime):
        try:
            await runtime.initialize()
            expected = DCA_SYSTEM_PROMPT
            if task_prompt:
                expected += "\n" + task_prompt
            assert runtime.agent._system_prompt == expected
        finally:
            await runtime.close()

    monkeypatch.setattr(worker, "serve_worker", inspect_prompt)
    asyncio.run(worker._run(worker.parse_args(worker_args)))
