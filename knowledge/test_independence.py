"""An Agent must work in a checkout with none of the other agents installed."""

import json
from pathlib import Path
import shutil
import subprocess
import sys

import pytest


AGENTS = {"loinc": "mapping-loinc", "hpo": None, "icd": "coding-icd10", "mondo": None}


@pytest.mark.parametrize("name", AGENTS)
def test_one_agent_checkout(tmp_path, name, mac_sandbox):
    root = Path(__file__).resolve().parents[1]
    package = name + "_agent"
    files = [
        root / item for item in ("config_loader.py", "dataclean", "lib/__init__.py", "lib/agent_runtime.py")
    ]
    for module in ("lib/terminology", "knowledge", package):
        files.extend(
            p for p in (root / module).glob("*.py") if not p.name.startswith(("test_", "conftest"))
        )
    files.extend((root / package).glob("skills/*/SKILL.md"))
    for file in files:
        dest = tmp_path / file.relative_to(root)
        dest.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(file, dest)
    # No real config, credentials, terminology snapshots, result files or patient tables.
    run = subprocess.run(
        [sys.executable, "-I", "-B", __file__, name],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert run.returncode == 0, run.stderr[-1800:] + run.stdout[-800:]
    (output,) = tmp_path.glob("knowledge/output/*/*/summary.json")
    report = json.loads(output.read_text())
    log = report["audit"]
    assert report["status"] == "complete" and log["agent"] == package + ".agent"
    assert log["model"] == "MiniMax-M3" and log["decision"]["id"] == "public-fixture"
    assert log["scripts"][0]["table_reads"] == ["entries.csv", "relations.csv"]
    assert {"Bash", "Read", "Write", "Edit", "Glob", "Grep"} <= set(log["tools"])
    assert log["skills_read"] == ([AGENTS[name]] if AGENTS[name] else [])
    assert report["model_requests"] == (4 if AGENTS[name] else 3)


def exercise(name):
    """Run the real CLI, AgentScope, file tools and model adapter with only fake I/O."""
    from importlib import import_module
    import runpy

    sys.path.insert(0, str(Path.cwd()))
    from lib.terminology.testing import setup_provider
    from knowledge import available

    blocked = {other + "_agent" for other in AGENTS if other != name} | {"icd_mondo"}
    assert not any((Path.cwd() / folder).exists() for folder in blocked)
    module, symbol = available()[name].factory.split(":")
    connector = import_module(module)

    class PublicFixture:
        version, source = "demo", "test://public"

        async def find(self, term):
            return [dict(id="public-fixture", name=term, match="label")]

        async def related(self, entry):
            return {"relation": ["fixture"]}

    steps = [("Skill", {"skill": AGENTS[name]})] if AGENTS[name] else []
    script = "from local_tables import read_csv\nprint(read_csv('entries.csv'))\nprint(read_csv('relations.csv'))"
    steps.extend(
        [
            ("Write", dict(file_path="/work/check.py", content=script)),
            ("Bash", dict(command="python check.py")),
            ("GenerateStructuredOutput", dict(status="found", id="public-fixture")),
        ]
    )
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(connector, symbol, PublicFixture)
        calls = setup_provider(patch, steps)
        if name == "hpo":
            import_module("hpo_agent.clinical")
        if name == "loinc":
            import_module("loinc_agent.clean_tables")
        route = [name] if name in ("icd", "mondo") else ["knowledge", name]
        sys.argv = ["dataclean", *route, "--demo", "--relations", "--online"]
        runpy.run_path("dataclean", run_name="__main__")
        assert len(calls) == len(steps)
        assert not blocked.intersection(sys.modules)


if __name__ == "__main__":
    exercise(sys.argv[1])
