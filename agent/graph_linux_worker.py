"""Start a graph-validation Agent in a Linux mount namespace with model networking."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys

from agent.harness_sandbox import WORKER_FILES, require_path_isolated, sandbox_visible_recursive_roots
from agent.linux_graph_sandbox import worker_command
from agent.worker_client import SandboxedWorkerConfig, WorkerLaunch


def build_linux_graph_worker_launch(config: SandboxedWorkerConfig) -> WorkerLaunch:
    project = config.project_root.resolve()
    workdir, runtime = config.agent_workdir.resolve(), config.runtime_root.resolve()
    home, scratch = runtime / "home", runtime / "tmp"
    public = [p.resolve(strict=True) for p in (*config.public_read_roots, *config.skill_dirs)]
    writable = [workdir, home, scratch]
    for private in ("agent", "lib", "workflow", "graph", "scoring", "evaluation_manifests",
                    "benchmarks", "model_config.local.yaml"):
        require_path_isolated(project / private, sandbox_visible_recursive_roots(*public, *writable),
                              error_message="public worker mount overlaps protected project files")
    require_path_isolated(runtime, [workdir, *public], error_message="worker runtime overlaps public inputs")
    for root in public:
        require_path_isolated(root, writable, error_message="read-only worker input overlaps write mount")
    code = [project / name for name in WORKER_FILES]
    if any(not p.is_file() or p.resolve() != p for p in code):
        raise ValueError("worker import allowlist must contain plain installed files")
    for directory in writable:
        directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    # The project directory itself must never be mounted: bwrap creates its
    # ancestors automatically when mounting each approved file.
    argv = [sys.executable, "-u", "-m", "agent.worker", "--workdir", str(workdir),
            "--max-iters", str(config.max_iters)]
    for root in config.skill_dirs:
        argv.extend(["--skills-dir", str(root.resolve())])
    for root in config.public_read_roots:
        argv.extend(["--public-read-dir", str(root.resolve())])
    if config.task_system_prompt:
        argv.append("--task-system-prompt=" + config.task_system_prompt)
    launch = worker_command(argv, cwd=workdir, read_roots=[*code, *public], write_roots=writable)
    profile = runtime / "worker_mounts.json"
    profile.write_text(json.dumps({"read_only": list(map(str, [*code, *public])),
                                   "writable": list(map(str, writable)), "model_network": True}, indent=2))
    env = {"HOME": str(home), "TMPDIR": str(scratch), "LANG": "C.UTF-8",
           "PATH": str(Path(sys.executable).parent) + os.pathsep + os.defpath, "PYTHONPATH": str(project),
           "PYTHONDONTWRITEBYTECODE": "1", "PYTHONNOUSERSITE": "1", "PYTHONSAFEPATH": "1",
           **config.model_environment, "DCA_HARNESS_SANDBOX": "1", "DCA_SKIP_LOCAL_MODEL_CONFIG": "1"}
    return WorkerLaunch(command=launch, cwd=workdir, env=env, profile_path=profile)
