"""Handoff to the offline script-only replay job. Does not start or reserve Test."""
from __future__ import annotations

import json
import os
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

from agent.harness import directory_sha256, load_submission
from agent.test_harness import _GraphBinding
from workflow.graph_optimization import snapshot_standalone
from workflow.graph_replay import load_graph_submission, snapshot_code
from workflow.graph_standalone import standalone_argv


def export(source: Path, dest: Path, digest: str, tables: set[str]) -> str:
    """Drop-in export for the server's offline.prepare, after winner verification."""
    package = source.parent
    host = package.parent
    if source != host / "reproducible_snapshot/pipeline" or source.resolve() != source:
        raise ValueError("expected the original validation pipeline")
    if (os.path.lexists(dest) or host.parent in dest.resolve().parents
            or os.path.lexists(host / "test_reservation.json")):
        raise ValueError("need a new script directory outside Val before Test reservation")
    binding = _GraphBinding.load(package)
    report = json.loads((host / "run_report.json").read_bytes())
    if (not binding or binding.identity["code_sha256"] != digest or binding.tables != set(tables)
            or report["status"] != "SUCCESS_REPRODUCIBLE" or report.get("standalone_identical") is not True
            or Path(report["reproducible_snapshot"]) != package):
        raise ValueError("script handoff requires a reproducible, standalone-equivalent Val winner")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "script"
        steps = root / "steps"
        selected = snapshot_standalone(source, steps, digest)
        sha = _write_entry(root, steps, tables, digest, selected)
        if (os.path.lexists(dest) or os.path.lexists(host / "test_reservation.json")
                or _GraphBinding.load(package).identity != binding.identity):
            raise ValueError("handoff identity changed during export")
        root.rename(dest)
    return sha


def export_winner(validation: Path, output: Path) -> dict:
    package = validation.resolve() / "host/reproducible_snapshot"
    binding = _GraphBinding.load(package)
    if not binding:
        raise ValueError("expected a graph Val winner")
    sha = export(package / "pipeline", output, binding.identity["code_sha256"], binding.tables)
    config = json.loads((output / "offline.json").read_bytes())
    return dict(snapshot_sha256=sha, original=config["source_code_sha256"],
                selected=config["script_code_sha256"], test_executions=0)


def _write_entry(root, steps, tables, digest, selected):
    sub = load_graph_submission(steps)
    shutil.copyfile(Path(__file__).with_name("standalone_entry.py"), root / "standalone.py")
    config = dict(repair=standalone_argv(sub.repair_argv), convert=standalone_argv(sub.convert_argv),
                  tables=sorted(tables), source_code_sha256=digest, script_code_sha256=selected)
    (root / "offline.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    submission = dict(schema_version=1, result_root="result", replay=dict(
        argv=["python", "-B", "standalone.py", "--raw", "{raw_root}", "--output", "{output_dir}"]))
    (root / "submission.json").write_text(json.dumps(submission, indent=2), encoding="utf-8")
    load_submission(root)
    return directory_sha256(root)


def export_rehearsal(source, dest, digest, tables):
    """Preview a round during Val without consuming the official Test."""
    if os.path.lexists(dest) or dest.resolve().is_relative_to(source.resolve()):
        raise ValueError("expected a fresh rehearsal directory")
    with TemporaryDirectory(dir=dest.parent) as tmp:
        root = Path(tmp) / "script"
        steps = root / "steps"
        if snapshot_code(source, steps) != digest:
            raise ValueError("round copy mismatch")
        sha = _write_entry(root, steps, tables, digest, digest)
        root.rename(dest)
    return sha
