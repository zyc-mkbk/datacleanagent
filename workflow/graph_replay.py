"""Validated, separately replayable repair/conversion stages for graph Val."""
from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import shutil
import signal
import stat
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

from agent.harness_sandbox import build_macos_sandbox_profile, sandbox_visible_recursive_roots


_PLACEHOLDER = re.compile(r"\{([^{}]+)\}")


@dataclass(frozen=True)
class GraphSubmission:
    repair_argv: tuple[str, ...]
    convert_argv: tuple[str, ...]
    code_files: tuple[str, ...]
    schema_version: int = 1


def _code_file(root: Path, name: str) -> Path:
    relative = Path(name)
    if relative.parts[:1] == ("inputs",) or relative.is_absolute() or ".." in relative.parts or any(part.startswith(".") for part in relative.parts):
        raise ValueError("code file must be a plain relative path")
    path = root / relative
    if path.is_symlink() or any(p.is_symlink() for p in path.parents if p != root and root in p.parents):
        raise ValueError("code symlink is forbidden")
    if root not in path.resolve().parents or not path.is_file():
        raise ValueError("declared code file is missing or escapes workdir")
    if path.suffix not in {".py", ".json", ".yaml", ".yml", ".txt"} or path.stat().st_size > 2 * 1024 * 1024:
        raise ValueError("unsupported or oversized code file")
    return path


def load_graph_submission(workdir: Path) -> GraphSubmission:
    root = Path(workdir).resolve()
    path = root / "graph_submission.json"
    if path.is_symlink():
        raise ValueError("submission symlink is forbidden")
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError("submission must be an object")
    files = data.get("code_files")
    version = data.get("schema_version")
    if type(version) is not int or version not in (1, 2) or not isinstance(files, list) or not files or not all(isinstance(f, str) for f in files):
        raise ValueError("graph submission must declare schema_version 1 or 2 and code_files")
    if len(set(files)) != len(files) or "graph_submission.json" in files:
        raise ValueError("duplicate or reserved code filename")
    for name in files:
        _code_file(root, name)
    stages = []
    for stage in ("repair", "convert"):
        if not isinstance(data.get(stage), dict):
            raise ValueError("each stage must be an object")
        argv = data[stage].get("argv")
        if not isinstance(argv, list) or len(argv) < 2 or not all(isinstance(a, str) and a for a in argv):
            raise ValueError("each stage must declare argv")
        if argv[0] not in {"python", "python3", "{python}"} or argv[1] not in files or not argv[1].endswith(".py"):
            raise ValueError("stage must execute a declared Python script, never a shell or inline code")
        names = {n for arg in argv for n in _PLACEHOLDER.findall(arg)}
        if names - {"python", "raw_root", "predictions", "output_dir"}:
            raise ValueError("unsupported stage placeholder")
        needed = {"raw_root", "output_dir"} | ({"predictions"} if stage == "repair" else set())
        if not needed.issubset(names):
            raise ValueError("stage is missing dynamic input/output placeholders")
        for arg in argv:
            if Path(_PLACEHOLDER.sub("dynamic", arg)).is_absolute() or ".." in Path(arg).parts:
                raise ValueError("static absolute or parent-relative stage argument is forbidden")
        stages.append(tuple(argv))
    return GraphSubmission(stages[0], stages[1], tuple(files), version)


def snapshot_code(source: Path, destination: Path) -> str:
    source, destination = Path(source).resolve(), Path(destination)
    submission = load_graph_submission(source)
    destination.mkdir(parents=True, exist_ok=False)
    for name in (*submission.code_files, "graph_submission.json"):
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / name, target)
    return tree_sha256(destination)


def tree_sha256(root: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(Path(root).rglob("*")):
        if path.is_symlink():
            raise ValueError("symlink in versioned artifact")
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(path.relative_to(root).as_posix().encode())
            digest.update(b"\0")
            with path.open("rb") as f:
                for block in iter(lambda: f.read(1024 * 1024), b""):
                    digest.update(block)
    return digest.hexdigest()


def collect_stage_review(scratch: Path, destination: Path) -> None:
    """Publish an explicit repair review after the sandbox child has exited."""
    try:
        directory = os.open(scratch, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
        try:
            fd = os.open("reviews.csv", os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK, dir_fd=directory)
        finally:
            os.close(directory)
    except OSError as exc:
        raise ValueError("repair must write its review CSV to GRAPH_REVIEW_PATH") from exc
    with os.fdopen(fd, "rb") as source:
        info = os.fstat(source.fileno())
        if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1 or info.st_size == 0:
            raise ValueError("repair review must be a nonempty regular file")
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=destination.parent) as staged:
            shutil.copyfileobj(source, staged)
            staged.flush()
            os.link(staged.name, destination)


async def execute_stage(*, workdir: Path, argv: tuple[str, ...], raw_root: Path,
                        predictions: Path | None, output_dir: Path, runtime_dir: Path,
                        timeout_seconds: float = 1800, review_path: Path | None = None) -> None:
    """Run one stage without network, credentials, or access to host-private paths."""
    if sys.platform not in {"darwin", "linux"}:
        raise RuntimeError("graph replay requires macOS sandbox-exec or Linux bubblewrap")
    if timeout_seconds <= 0:
        raise ValueError("replay timeout must be positive")
    workdir, raw_root = Path(workdir).resolve(), Path(raw_root).resolve()
    output_dir, runtime_dir = Path(output_dir).resolve(), Path(runtime_dir).resolve()
    if output_dir.exists() or raw_root == output_dir or raw_root in output_dir.parents:
        raise ValueError("stage output must be a fresh directory outside its input")
    runtime_dir.mkdir(parents=True, exist_ok=False)
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    home, scratch = runtime_dir / "home", runtime_dir / "tmp"
    home.mkdir()
    scratch.mkdir()
    # A Linux bind mount needs an existing directory. Give the child a fresh
    # output path inside its own scratch; keep the destination's siblings private.
    target = scratch / "result" if sys.platform == "linux" else output_dir
    values = {"python": sys.executable, "raw_root": str(raw_root), "predictions": str(predictions or ""), "output_dir": str(target)}
    command = [sys.executable, *[arg.format_map(values) for arg in argv[1:]]]
    if sys.platform == "linux":
        from agent.linux_graph_sandbox import offline_command
        inputs = [workdir, raw_root, *([Path(predictions)] if predictions else [])]
        command = offline_command(command, cwd=workdir, read_roots=inputs, write_roots=[home, scratch])
    else:
        profile = runtime_dir / "stage.sb"
        read_roots = sandbox_visible_recursive_roots(workdir, raw_root, home, scratch)
        profile.write_text(build_macos_sandbox_profile(
            executable=Path(sys.executable), read_roots=read_roots,
            write_roots=[output_dir, home, scratch, Path("/dev/null")], allow_network=False,
            literal_read_paths=[Path(predictions)] if predictions else [],
        ), encoding="utf-8")
        command = ["/usr/bin/sandbox-exec", "-f", str(profile), *command]
    environment = {"HOME": str(home), "TMPDIR": str(scratch), "PATH": os.defpath,
                   "PYTHONDONTWRITEBYTECODE": "1", "LANG": "en_US.UTF-8"}
    if review_path is not None:
        environment["GRAPH_REVIEW_PATH"] = str(scratch / "reviews.csv")
    with (runtime_dir / "stdout.log").open("wb") as stdout, (runtime_dir / "stderr.log").open("wb") as stderr:
        process = await asyncio.create_subprocess_exec(
            *command, cwd=str(workdir), env=environment,
            stdout=stdout, stderr=stderr, start_new_session=True)
        try:
            await asyncio.wait_for(process.wait(), timeout=timeout_seconds)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
            await process.wait()
            raise
    if process.returncode != 0:
        raise RuntimeError(f"stage failed (exit {process.returncode}); see host-private replay logs")
    if not target.is_dir() or target.is_symlink() or any(p.is_symlink() or not (p.is_file() or p.is_dir()) for p in target.rglob("*")):
        raise ValueError("stage did not create a plain output directory")
    if review_path is not None:
        collect_stage_review(scratch, review_path)
    if target != output_dir:
        shutil.move(str(target), str(output_dir))
