"""Mediate script requests through the active agent's permitted views and endpoints."""

import asyncio
import hashlib
import json
import re
import tempfile
from pathlib import Path
from agentscope.tool import ExecResult
from .workspace import NAME, ScriptBackend, _isolated_python

# The child receives no credentials, local paths, host dataframes or reference data.
RUNNER = r"""
import json, runpy, sys, types
wire, sys.stdout = sys.stdout, sys.stderr
class Response:
    def __init__(self, status, data):
        self.status_code, self.data = status, data
        self.ok = status == 200
        self.text = json.dumps(data, ensure_ascii=False)
    def json(self):
        return self.data
    def raise_for_status(self):
        if not self.ok:
            raise RuntimeError(self.text)
def get(url, params=None, *, headers=None, timeout=None):
    print(json.dumps([url, params or {}]), file=wire, flush=True)
    return Response(*json.loads(sys.stdin.buffer.readline()))
sys.modules["requests"] = types.ModuleType("requests")
sys.modules["requests"].get = get
if len(sys.argv) == 4 and sys.argv[3] == "table":
    def read_csv(name):
        result = get("local:table", {"view": name})
        result.raise_for_status()
        return result.json()
    sys.modules["local_tables"] = types.ModuleType("local_tables")
    sys.modules["local_tables"].read_csv = read_csv
runpy.run_path(sys.argv[2], run_name="__main__")
"""


class ScriptRunner(ScriptBackend):
    """The native Bash tool runs Python in isolation. Subclasses check each HTTP request."""

    def __init__(self, client, project, context=None, *, table=None):
        super().__init__(project, context)
        self.client, self.table = client, table
        self.table_reads, self.views = [], {}
        if table is not None or context is None:
            del self.inputs["/work/context.json"]
        self.requests, self.runs, self.cache = [], [], {}
        self.demo_scripts = {} if project.get("item") == "demo" else None
        self.lock = asyncio.Lock()

    async def local_query(self, params):
        return 403, {"error": "No local tables in this session"}

    async def exec_shell(self, command, *, cwd=None, timeout=None):
        if command[:2] != ["/bin/sh", "-c"]:
            return await super().exec_shell(command, cwd=cwd, timeout=timeout)
        match = re.fullmatch(r"python3? +(?:/work/)?(" + NAME + r"\.py)", command[2].strip())
        if cwd not in (None, "/work") or not match or "/work/" + match[1] not in self.notes:
            return ExecResult(2, b"", b"Only python filename.py on a saved /work script is supported")
        async with self.lock:
            snapshot = self.snapshot()
            source = snapshot["/work/" + match[1]]
            digest = hashlib.sha256(source).hexdigest()
            if self.demo_scripts is not None:
                self.demo_scripts[digest] = source.decode(errors="replace")
            run = {"sha256": digest, "bytes": len(source), "first_request": len(self.requests)}
            self.runs.append(run)
            start = len(self.table_reads)
            result = await self._execute(snapshot, match[1], min(timeout or 75, 75))
            if self.table is not None:
                run["table_reads"] = self.table_reads[start:]
            run.update(exit_code=result.exit_code, requests=len(self.requests) - run["first_request"])
            return result

    async def _execute(self, snapshot, name, timeout):
        with tempfile.TemporaryDirectory(prefix="term-") as tmp, tempfile.TemporaryFile() as out:
            root = Path(tmp).resolve()
            for path, data in snapshot.items():
                (root / Path(path).name).write_bytes(data)
            (root / ".runner.py").write_text(RUNNER, encoding="utf-8")
            mode = ["table"] if self.table is not None else []
            proc = await asyncio.create_subprocess_exec(
                *_isolated_python(root, ".runner.py"),
                name,
                *mode,
                cwd=root,
                env={"HOME": str(root), "LC_ALL": "C"},
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=out,
                limit=4096,
            )
            try:
                async with asyncio.timeout(timeout):
                    while line := await proc.stdout.readline():
                        packet = json.loads(line)
                        if not isinstance(packet, list) or len(packet) != 2:
                            return ExecResult(1, b"", b"Invalid request")
                        if packet[0] == "local:table":
                            response = await self.local_query(packet[1])
                        elif len(self.requests) >= 24:
                            return ExecResult(1, b"", b"Invalid request or item request limit")
                        else:
                            response = await self.request(*packet)
                        proc.stdin.write(json.dumps(response).encode() + b"\n")
                        await proc.stdin.drain()
                    await proc.wait()
            except TimeoutError:
                return ExecResult(-1, b"", b"timed out")
            except (ConnectionError, ValueError, RecursionError):
                return ExecResult(1, b"", b"Invalid script request")
            finally:
                proc.stdin.close()
                if proc.returncode is None:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    await proc.stdout.read()
                    await proc.wait()
            out.seek(0)
            data = out.read(12289).replace(str(root).encode(), b"/work")
            if len(data) > 12288:
                data = data[:12288] + b"\n[Output truncated. Print selected fields only.]"
            return ExecResult(
                proc.returncode, b"" if proc.returncode else data, data if proc.returncode else b""
            )
