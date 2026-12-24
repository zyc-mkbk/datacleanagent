"""Per-item scratch space for the six native AgentScope file and command tools."""

import asyncio
import json
import re
import shutil
import subprocess
import sys
import tempfile
import time
from importlib.resources import files
from pathlib import Path

from agentscope.permission import PermissionBehavior, PermissionMode, PermissionRule
from agentscope.tool import BackendBase, Bash, Edit, ExecResult, Glob, Grep, Read, Write


GLOB_HELPER = str(files("agentscope.tool._builtin._scripts") / "_glob_helper.py")
SANDBOX = Path("/usr/bin/sandbox-exec")
NAME = r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,95}"


def call_record(block):
    """Log the operation and a bounded error category, not file contents or script output."""
    entry = {"name": block.name, "state": str(block.state)}
    if entry["state"] == "denied":
        return {**entry, "error": "permission_denied"}
    if entry["state"] != "success" and block.name in {"Read", "Write", "Edit", "Bash", "Glob", "Grep"}:
        kinds = {
            "只读输入": "read_only_input",
            "草稿限": "file_limit",
            "只能在 /work": "invalid_path",
            "absolute path": "invalid_path",
            "read the file first": "read_before_write",
            "sandbox_apply": "sandbox_blocked",
            "sandbox-exec": "sandbox_unavailable",
            "Only python": "unsupported_command",
            "timed out": "timeout",
            "not found": "not_found",
        }
        text = str(block.output)
        entry["error"] = next((reason for key, reason in kinds.items() if key in text), "tool_error")
    return entry


def allow_workspace(agent):
    """The CLI has no interactive approver. Refuse unsupported calls and let the model recover."""
    permissions = agent.state.permission_context
    permissions.mode = PermissionMode.DONT_ASK
    rules = permissions.allow_rules
    for tool, pattern in [
        ("Write", "/work/*"),
        ("Edit", "/work/*"),
        ("Bash", "python:*"),
        ("Bash", "python3:*"),
    ]:
        rules.setdefault(tool, []).append(
            PermissionRule(
                tool_name=tool, rule_content=pattern, behavior=PermissionBehavior.ALLOW, source="session"
            )
        )


class ScriptBackend(BackendBase):
    """The model sees a flat virtual directory, never a path in the repository."""

    def __init__(self, project, context):
        self.inputs = {
            f"/work/{k}.json": json.dumps(v, ensure_ascii=False, indent=2).encode()
            for k, v in (("item", project), ("context", context))
        }
        self.notes = {}
        self.modified = {}

    def tools(self):
        shell = Bash(backend=self)
        shell.description = (
            "Run a saved /work script using python filename.py. "
            "Only requests.get to approved terminology endpoints is supported."
        )
        return [
            shell,
            Read(backend=self, model_input_types=["text"]),
            Write(backend=self),
            Edit(backend=self),
            Glob(backend=self),
            Grep(backend=self),
        ]

    def snapshot(self):
        return {**self.notes, **self.inputs}

    async def getcwd(self):
        return "/work"

    async def is_dir(self, path):
        return path in ("/work", "/work/")

    async def file_exists(self, path):
        return path in self.snapshot()

    async def stat_mtime(self, path):
        return self.modified.get(path, 0.0)

    async def read_file(self, path):
        return self.snapshot()[path]

    async def write_file(self, path, data):
        if path.lower() in self.inputs:
            raise PermissionError("只读输入由程序维护。请用 Write 新建 /work/check.py 等草稿。")
        if not re.fullmatch("/work/" + NAME, path):
            raise PermissionError("只能在 /work 创建或修改自己的草稿")
        if any(other.lower() == path.lower() and other != path for other in self.notes):
            raise ValueError("草稿文件名不能只在大小写上有差异")
        if len(data) > 65536 or (path not in self.notes and len(self.notes) >= 16):
            raise ValueError("草稿限 16 个文件，每个不超过 64 KiB")
        self.notes[path] = data
        self.modified[path] = time.time()

    async def exec_shell(self, command, *, cwd=None, timeout=None):
        if cwd not in (None, "/work"):
            raise PermissionError("工作目录仅限 /work")
        return await asyncio.to_thread(_execute, command, self.snapshot(), min(timeout or 10, 10))


def _execute(command, snapshot, timeout):
    # Materialize only this item's virtual files. No host directory is mounted.
    with tempfile.TemporaryDirectory(prefix="term-") as tmp:
        root = Path(tmp).resolve()
        for path, data in snapshot.items():
            (root / Path(path).name).write_bytes(data)
        if command[:2] == ["python3", GLOB_HELPER] and command[-1] == "--base-dir=/work":
            args = [sys.executable, "-ISB", GLOB_HELPER, command[2], f"--base-dir={root}"]
        elif command[:2] == ["rg", "--no-config"] and command[-1] in ("/work", *snapshot):
            rg = shutil.which("rg") or "/Applications/ChatGPT.app/Contents/Resources/rg"
            if not Path(rg).is_file():
                return ExecResult(2, b"", b"ripgrep not found")
            args = [
                rg,
                "--no-ignore-parent",
                "--no-ignore-global",
                *command[1:-1],
                str(root / command[-1].removeprefix("/work").lstrip("/")),
            ]
        else:
            raise PermissionError("不支持该工作区操作")
        # In particular, never forward the host's API credentials or Python startup hooks.
        with tempfile.TemporaryFile() as out:
            try:
                proc = subprocess.run(
                    args,
                    cwd=root,
                    env={"HOME": str(root), "LC_ALL": "C"},
                    stdin=subprocess.DEVNULL,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    timeout=timeout,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return ExecResult(-1, b"", b"timed out")
            out.seek(0)
            data = out.read(65537).replace(str(root).encode(), b"/work")
            if len(data) > 65536:
                return ExecResult(1, b"", b"Output exceeds 64 KiB")
            return ExecResult(
                proc.returncode, data if proc.returncode == 0 else b"", data if proc.returncode else b""
            )


def _isolated_python(root, name):
    """No shell expansion, network, writable disk or fallback to unsandboxed Python."""
    if sys.platform != "darwin" or not SANDBOX.is_file():
        raise RuntimeError("此模式需要 macOS sandbox-exec，已拒绝直接执行")
    python = json.dumps(str(Path(sys.executable).resolve()))
    lib = Path(sys.prefix).resolve() / "lib"
    site = lib / f"python{sys.version_info.major}.{sys.version_info.minor}" / "site-packages"
    profile = f"""(version 1)
(deny default)
(import "system.sb")
(deny network* process-fork mach-lookup mach-register)
(allow process-exec (literal {python}))
(allow file-read* file-map-executable (literal {python}) (subpath {json.dumps(str(lib))}))
(deny file-read* file-map-executable (subpath {json.dumps(str(site))}))
(allow file-read* (subpath {json.dumps(str(root))}))
"""
    launcher = (
        "import resource,runpy,sys\n"
        "resource.setrlimit(resource.RLIMIT_CPU,(5,5))\n"
        "resource.setrlimit(resource.RLIMIT_FSIZE,(131072,131072))\n"
        "runpy.run_path(sys.argv[1],run_name='__main__')"
    )
    return [
        str(SANDBOX),
        "-p",
        profile,
        str(Path(sys.executable).resolve()),
        "-ISB",
        "-X",
        "utf8",
        "-c",
        launcher,
        name,
    ]
