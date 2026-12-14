from __future__ import annotations

import asyncio
import json
import os
import signal
import sys
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TextIO

from agent.harness_sandbox import (
    build_macos_sandbox_profile,
    require_path_isolated,
    sandbox_visible_recursive_roots,
    worker_literal_paths,
)


@dataclass(frozen=True)
class SandboxedWorkerConfig:
    project_root: Path
    agent_workdir: Path
    runtime_root: Path
    public_read_roots: tuple[Path, ...]
    skill_dirs: tuple[Path, ...]
    max_iters: int
    model_environment: dict[str, str]
    task_system_prompt: str = ""


@dataclass(frozen=True)
class WorkerLaunch:
    command: list[str]
    cwd: Path
    env: dict[str, str]
    profile_path: Path


def build_sandboxed_worker_launch(config: SandboxedWorkerConfig) -> WorkerLaunch:
    if sys.platform != "darwin" or not Path("/usr/bin/sandbox-exec").is_file():
        raise RuntimeError("Data Clean Agent validation harness requires macOS sandbox-exec")
    project = config.project_root.expanduser().resolve()
    workdir = config.agent_workdir.expanduser().resolve()
    runtime = config.runtime_root.expanduser().resolve()
    home = runtime / "home"
    scratch = runtime / "tmp"
    read_roots = sandbox_visible_recursive_roots(
        workdir, *config.public_read_roots, *config.skill_dirs, include_shell_state=True,
    )
    # Reject a misplaced public input, skill or experiment which would make host code
    # recursively readable despite the literal allowlist for worker imports.
    for name in ("agent", "lib", "workflow", "scoring", "evaluation_manifests", "benchmarks", "model_config.local.yaml"):
        require_path_isolated(project / name, (*read_roots, home, scratch),
                              error_message="public sandbox roots overlap protected project files")
    for directory in (workdir, runtime, home, scratch):
        directory.mkdir(parents=True, exist_ok=True)
    literal_read_paths = worker_literal_paths(project)
    profile_path = runtime / "agent.sb"
    profile_path.write_text(
        build_macos_sandbox_profile(
            executable=Path(sys.executable),
            read_roots=[path for path in read_roots if path.exists()],
            write_roots=[workdir, home, scratch, Path("/dev/null")],
            allow_network=True,
            literal_read_paths=[path for path in literal_read_paths if path.exists()],
        ),
        encoding="utf-8",
    )

    environment = {
        "HOME": str(home),
        "TMPDIR": str(scratch),
        "PATH": str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", os.defpath),
        "LANG": os.environ.get("LANG", "en_US.UTF-8"),
        "LC_ALL": os.environ.get("LC_ALL", "en_US.UTF-8"),
        "PYTHONDONTWRITEBYTECODE": "1",
        "PYTHONPATH": str(project),
        "DCA_HARNESS_SANDBOX": "1",
        **config.model_environment,
        "DCA_SKIP_LOCAL_MODEL_CONFIG": "1",
    }
    command = [
        "/usr/bin/sandbox-exec",
        "-f",
        str(profile_path),
        sys.executable,
        "-u",
        "-m",
        "agent.worker",
        "--workdir",
        str(workdir),
        "--max-iters",
        str(config.max_iters),
    ]
    for skill_dir in config.skill_dirs:
        command.extend(["--skills-dir", str(skill_dir.resolve())])
    for directory in config.public_read_roots:
        command.extend(["--public-read-dir", str(directory.resolve())])
    if config.task_system_prompt:
        command.append(f"--task-system-prompt={config.task_system_prompt}")
    return WorkerLaunch(
        command=command,
        cwd=workdir,
        env=environment,
        profile_path=profile_path,
    )


class JsonlWorkerClient:
    def __init__(
        self,
        *,
        command: list[str],
        cwd: str | Path,
        env: dict[str, str] | None,
        output: TextIO | None = None,
        startup_timeout: float = 60.0,
        shutdown_timeout: float = 5.0,
        stream_limit: int | None = None,
        train_self_check: Callable[[], Awaitable[dict[str, Any]]] | None = None,
        train_self_check_timeout: float | None = None,
    ) -> None:
        self.command = list(command)
        self.cwd = Path(cwd).resolve()
        self.env = env
        self.output = output or sys.stderr
        self.startup_timeout = startup_timeout
        self.shutdown_timeout = shutdown_timeout
        self.stream_limit = stream_limit
        self.train_self_check = train_self_check
        self.train_self_check_timeout = train_self_check_timeout
        self._checking: asyncio.Future[dict[str, Any]] | None = None
        self.process: asyncio.subprocess.Process | None = None
        self._request_id = 0
        self._lock = asyncio.Lock()
        self._shutdown_lock = asyncio.Lock()
        self._stderr_task: asyncio.Task[None] | None = None

    async def start(self) -> None:
        if self.process is not None:
            return
        environment = dict(os.environ if self.env is None else self.env)
        environment.pop("DCA_TRAIN_SELF_CHECK", None)
        if self.train_self_check is not None:
            environment["DCA_TRAIN_SELF_CHECK"] = "1"
        self.process = await asyncio.create_subprocess_exec(
            *self.command,
            **({"limit": self.stream_limit} if self.stream_limit is not None else {}),
            cwd=str(self.cwd),
            env=environment,
            stdin=asyncio.subprocess.PIPE,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            start_new_session=True,
        )
        self._stderr_task = asyncio.create_task(self._pump_stderr())
        ready = await asyncio.wait_for(self._read_message(), timeout=self.startup_timeout)
        if ready != {"event": "ready"}:
            raise RuntimeError(f"unexpected Data Clean Agent worker startup message: {ready}")

    async def request(self, command: str, **payload: Any) -> dict[str, Any]:
        async with self._lock:
            if self.process is None or self.process.returncode is not None:
                raise RuntimeError("Data Clean Agent worker is not running")
            assert self.process.stdin is not None
            self._request_id += 1
            request_id = self._request_id
            message = {"id": request_id, "command": command, **payload}
            self.process.stdin.write((json.dumps(message, ensure_ascii=False) + "\n").encode())
            await self.process.stdin.drain()
            sequence = 0
            while True:
                response = await self._read_message()
                if type(response.get("id")) is not int or response["id"] != request_id:
                    raise RuntimeError("Data Clean Agent worker response id mismatch")
                if "event" not in response:
                    break
                sequence += 1
                if (command != "run_turn" or self.train_self_check is None
                        or type(response.get("check_id")) is not int
                        or response != {"event": "train_self_check", "id": request_id, "check_id": sequence}):
                    raise RuntimeError("Unexpected or out-of-order worker event")
                # The outer turn owns _lock. Reply directly, never re-enter request().
                await self._answer_check(self.process.stdin, request_id, sequence)
            if response.get("error"):
                error = response["error"]
                raise RuntimeError(
                    f"Data Clean Agent worker {error.get('type', 'error')}: {error.get('message', '')}",
                )
            result = response.get("result")
            if not isinstance(result, dict):
                raise RuntimeError(f"Data Clean Agent worker returned an invalid result: {response}")
            return result

    async def _answer_check(self, writer: asyncio.StreamWriter, turn: int, sequence: int) -> None:
        assert self.train_self_check is not None
        try:
            self._checking = asyncio.ensure_future(self.train_self_check())
            feedback = await asyncio.wait_for(self._checking, self.train_self_check_timeout)
            if not isinstance(feedback, dict):
                raise TypeError("invalid Train feedback")
            json.dumps(feedback, allow_nan=False)
        except asyncio.TimeoutError:
            feedback = {"status": "TIMEOUT", "error": "Train 自检超时，请检查程序耗时。"}
        except Exception:
            # Raw exceptions may include patient data, secrets or private host paths.
            feedback = {"status": "ERROR", "error": "Train 自检失败，请检查声明文件和执行入口。"}
        finally:
            self._checking = None
        reply = {"event": "train_self_check_result", "id": turn, "check_id": sequence, "result": feedback}
        writer.write((json.dumps(reply, ensure_ascii=False, allow_nan=False) + "\n").encode())
        await writer.drain()

    async def run_turn(self, prompt: str) -> dict[str, Any]:
        return await self.request("run_turn", prompt=prompt)

    async def clear_file_cache(self) -> None:
        await self.request("clear_file_cache")

    async def close(self) -> None:
        async with self._shutdown_lock:
            process = self.process
            if process is None:
                return
            if process.returncode is None:
                try:
                    await asyncio.wait_for(
                        self.request("close"),
                        timeout=self.shutdown_timeout,
                    )
                    if not await self._wait_for_exit(process):
                        await self._terminate_with_escalation(process)
                except (
                    asyncio.TimeoutError,
                    BrokenPipeError,
                    ConnectionError,
                    RuntimeError,
                ):
                    await self._terminate_with_escalation(process)
            await self._finalize_process(process)

    async def interrupt(self, *, force: bool = False) -> None:
        async with self._shutdown_lock:
            if self._checking is not None:
                self._checking.cancel()
            process = self.process
            if process is None:
                return
            if process.returncode is None:
                if force:
                    self._signal_process_group(process, signal.SIGKILL)
                    if not await self._wait_for_exit(process):
                        raise RuntimeError("Data Clean Agent worker did not exit after SIGKILL")
                else:
                    await self._terminate_with_escalation(process)
            await self._finalize_process(process)

    async def _terminate_with_escalation(
        self,
        process: asyncio.subprocess.Process,
    ) -> None:
        for requested_signal in (signal.SIGINT, signal.SIGTERM):
            if process.returncode is not None:
                return
            self._signal_process_group(process, requested_signal)
            if await self._wait_for_exit(process):
                return
        if process.returncode is None:
            self._signal_process_group(process, signal.SIGKILL)
            if not await self._wait_for_exit(process):
                raise RuntimeError("Data Clean Agent worker did not exit after SIGKILL")

    async def _wait_for_exit(
        self,
        process: asyncio.subprocess.Process,
    ) -> bool:
        if process.returncode is not None:
            return True
        try:
            await asyncio.wait_for(
                process.wait(),
                timeout=self.shutdown_timeout,
            )
        except asyncio.TimeoutError:
            return False
        return True

    @staticmethod
    def _signal_process_group(
        process: asyncio.subprocess.Process,
        requested_signal: signal.Signals,
    ) -> None:
        try:
            os.killpg(process.pid, requested_signal)
        except ProcessLookupError:
            pass

    async def _finalize_process(
        self,
        process: asyncio.subprocess.Process,
    ) -> None:
        stderr_task = self._stderr_task
        if stderr_task is not None:
            try:
                await asyncio.wait_for(
                    asyncio.shield(stderr_task),
                    timeout=self.shutdown_timeout,
                )
            except asyncio.TimeoutError:
                stderr_task.cancel()
                await asyncio.gather(stderr_task, return_exceptions=True)
        if self.process is process and process.returncode is not None:
            self.process = None
        if process.returncode is not None:
            self._stderr_task = None

    async def _read_message(self) -> dict[str, Any]:
        if self.process is None or self.process.stdout is None:
            raise RuntimeError("Data Clean Agent worker is not running")
        line = await self.process.stdout.readline()
        if not line:
            code = await self.process.wait()
            raise RuntimeError(f"Data Clean Agent worker exited before responding: returncode={code}")
        try:
            payload = json.loads(line)
        except json.JSONDecodeError as exc:
            raise RuntimeError(f"Data Clean Agent worker polluted the JSONL control channel: {line!r}") from exc
        if not isinstance(payload, dict):
            raise RuntimeError("Data Clean Agent worker response must be a JSON object")
        return payload

    async def _pump_stderr(self) -> None:
        if self.process is None or self.process.stderr is None:
            return
        while True:
            line = await self.process.stderr.readline()
            if not line:
                return
            self.output.write(line.decode(errors="replace"))
            self.output.flush()
