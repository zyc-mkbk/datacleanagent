from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from dataclasses import asdict, is_dataclass
from pathlib import Path
from typing import Any, TextIO

from agent.runtime import DataCleanAgentConfig, DataCleanAgentRuntime


def require_sandbox_launcher() -> None:
    if os.environ.get("DCA_HARNESS_SANDBOX") != "1":
        raise RuntimeError("worker must be started by the trusted Harness launcher")


def _write_message(writer: TextIO, payload: dict[str, Any]) -> None:
    writer.write(json.dumps(payload, ensure_ascii=False) + "\n")
    writer.flush()


def _result_payload(value: Any) -> Any:
    if is_dataclass(value):
        return asdict(value)
    if hasattr(value, "model_dump"):
        return value.model_dump(mode="json")
    return value


class _TrainChecks:
    """The worker exclusively owns stdin for the duration of one run_turn."""

    def __init__(self, reader: TextIO, writer: TextIO) -> None:
        self.reader = reader
        self.writer = writer
        self.turn_id: int | None = None
        self.sequence = 0
        self.lock = asyncio.Lock()

    async def __call__(self) -> dict[str, Any]:
        async with self.lock:
            if self.turn_id is None:
                raise RuntimeError("Train self-check requires an active turn")
            self.sequence += 1
            _write_message(self.writer, {"event": "train_self_check", "id": self.turn_id,
                                         "check_id": self.sequence})
            reply = json.loads(await asyncio.to_thread(self.reader.readline))
            if (not isinstance(reply, dict) or reply.get("event") != "train_self_check_result"
                    or type(reply.get("id")) is not int or reply["id"] != self.turn_id
                    or type(reply.get("check_id")) is not int or reply["check_id"] != self.sequence
                    or not isinstance(reply.get("result"), dict)):
                raise RuntimeError("Train self-check reply mismatch")
            return reply["result"]


async def serve_worker(
    runtime: Any,
    *,
    reader: TextIO = sys.stdin,
    writer: TextIO = sys.stdout,
) -> None:
    checks = _TrainChecks(reader, writer)
    if os.environ.pop("DCA_TRAIN_SELF_CHECK", "") == "1":
        runtime.train_self_check = checks
    await runtime.initialize()
    _write_message(writer, {"event": "ready"})
    closed = False
    try:
        for raw_line in reader:
            if not raw_line.strip():
                continue
            request_id: Any = None
            try:
                request = json.loads(raw_line)
                request_id = request.get("id")
                command = request.get("command")
                if command == "run_turn":
                    prompt = str(request.get("prompt") or "")
                    checks.turn_id = request_id
                    checks.sequence = 0
                    try:
                        result = await runtime.run_turn(prompt)
                    finally:
                        checks.turn_id = None
                    _write_message(
                        writer,
                        {"id": request_id, "result": _result_payload(result)},
                    )
                elif command == "clear_file_cache":
                    if runtime.agent is None:
                        raise RuntimeError("runtime is not initialized")
                    await runtime.agent.state.tool_context.clean_file_cache()
                    _write_message(
                        writer,
                        {"id": request_id, "result": {"status": "SUCCESS"}},
                    )
                elif command == "close":
                    await runtime.close()
                    closed = True
                    _write_message(
                        writer,
                        {"id": request_id, "result": {"status": "CLOSED"}},
                    )
                    break
                else:
                    raise ValueError(f"unsupported worker command: {command}")
            except Exception as exc:
                _write_message(
                    writer,
                    {
                        "id": request_id,
                        "error": {
                            "type": type(exc).__name__,
                            "message": str(exc),
                        },
                    },
                )
    finally:
        if not closed:
            await runtime.close()


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Persistent JSONL worker for DataCleanAgentRuntime.")
    parser.add_argument("--workdir", required=True)
    parser.add_argument("--max-iters", type=int, default=10_000)
    parser.add_argument("--skills-dir", action="append", default=[])
    parser.add_argument("--public-read-dir", action="append", default=[])
    parser.add_argument("--task-system-prompt", default="")
    return parser.parse_args(argv)


async def _run(args: argparse.Namespace) -> None:
    runtime = DataCleanAgentRuntime(
        DataCleanAgentConfig(
            workdir=Path(args.workdir),
            max_iters=args.max_iters,
            skill_dirs=tuple(Path(item) for item in args.skills_dir),
            public_read_roots=tuple(Path(item) for item in args.public_read_dir),
            task_system_prompt=args.task_system_prompt,
        ),
        output=sys.stderr,
    )
    await serve_worker(runtime)


def main(argv: list[str] | None = None) -> int:
    require_sandbox_launcher()
    args = parse_args(argv)
    try:
        asyncio.run(_run(args))
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
