"""Signal-aware shutdown for the terminal workflows."""
from __future__ import annotations

import asyncio
import signal
from typing import Awaitable, TypeVar


_ResultT = TypeVar("_ResultT")
_TERMINAL_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)


async def run_with_terminal_signals(
    operation: Awaitable[_ResultT],
) -> tuple[_ResultT, signal.Signals | None]:
    loop = asyncio.get_running_loop()
    task = asyncio.current_task()
    if task is None:
        raise RuntimeError("terminal signal handling requires a current asyncio task")
    received: signal.Signals | None = None
    installed: list[signal.Signals] = []

    def cancel(signum: signal.Signals) -> None:
        nonlocal received
        if received is None:
            received = signum
            task.cancel()

    try:
        for signum in _TERMINAL_SIGNALS:
            try:
                loop.add_signal_handler(signum, cancel, signum)
            except (NotImplementedError, RuntimeError):
                continue
            installed.append(signum)
        result = await operation
        return result, received
    finally:
        for signum in installed:
            loop.remove_signal_handler(signum)
