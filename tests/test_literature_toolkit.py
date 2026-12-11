"""Exercise the actual AgentScope group and all registered functions on synthetic CSVs."""
import asyncio
import csv
import json
import uuid
from pathlib import Path

import pytest
from agentscope.message import ToolCallBlock
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState
from agent.runtime import build_toolkit
from lib.literature_tools import MAX_BYTES, MODULES
from test_literature_clinical import CASES as CLINICAL
from test_literature_matching import CASES as MATCHING
from test_literature_quality import CASES as QUALITY


EDIT = {
    "before_rows": [{"id": "a", "v": "old"}, {"id": "b", "v": "rare"}, {"id": "c", "v": "mix"}],
    "after_rows": [{"id": "c", "v": "x"}, {"id": "b", "v": "changed"}, {"id": "a", "v": "new"}],
    "example_rows": [{"src": "old", "dst": "new"}, {"src": "mix", "dst": "x"}, {"src": "mix", "dst": "y"}],
    "key_columns": ["id"], "value_column": "v", "observed_column": "src", "corrected_column": "dst",
}
CASES = {**CLINICAL, **QUALITY, **{name: (args, {}) for name, args in MATCHING.items()},
         "audit_proposed_replacements": (EDIT, {"supported": 1, "ambiguous": 1, "unsupported": 1,
                                                "review_rows": [1, 2]})}
TOOLS = {fn.__name__: (fn, source, origin) for module in MODULES for fn, source, origin in module.TOOLS}


def state():
    return AgentState(permission_context=PermissionContext(mode=PermissionMode.BYPASS))


async def call(toolkit, agent_state, name, args):
    block = ToolCallBlock(id=uuid.uuid4().hex, name=name, input=json.dumps(args))
    async for response in toolkit.call_tool(block, agent_state):
        pass
    return response.state, "\n".join(x.text for x in response.content if hasattr(x, "text"))


def write_inputs(root, inputs):
    params = {}
    for key, value in inputs.items():
        if not key.endswith("_rows"):
            params[key] = value
            continue
        path = root / (key + ".csv")
        with path.open("w", encoding="utf-8-sig", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=list(value[0]))
            writer.writeheader()
            writer.writerows(value)
        params[key.removesuffix("_rows") + "_csv"] = str(path)
    return params


def test_activation_and_full_coverage(tmp_path):
    async def exercise():
        workdir = tmp_path / "work"
        workdir.mkdir()
        mount = tmp_path / "skills/synthetic"
        mount.mkdir(parents=True)
        (mount / "SKILL.md").write_text("---\nname: synthetic\ndescription: synthetic example\n---\nCheck the sample.")
        toolkit = build_toolkit(workdir, skill_dirs=(mount.parent,))
        a = state()
        async def visible():
            return {x["function"]["name"] for x in await toolkit.get_tool_schemas(a.tool_context.activated_groups)}
        basic = {"Read", "Write", "Edit", "Glob", "Grep", "Bash", "Skill", "reset_tools",
                 "TaskCreate", "TaskGet", "TaskList", "TaskUpdate"}
        assert set(CASES) == set(TOOLS)
        assert await visible() == basic
        assert (await call(toolkit, a, "ehr_observation_mask", {}))[0] == "error"
        assert (await call(toolkit, a, "reset_tools", {"literature": True}))[0] == "success"
        assert await visible() == basic | set(CASES)
        assert (await call(toolkit, a, "reset_tools", {"literature": False}))[0] == "success"
        assert await visible() == basic
    asyncio.run(exercise())


def test_native_task_list_in_ordinary_session(tmp_path):
    async def exercise():
        toolkit = build_toolkit(tmp_path)
        agent = AgentState()
        assert agent.permission_context.mode == PermissionMode.DEFAULT
        subject = "核对住院键"
        arguments = {"subject": subject, "description": "检查住院键是否重复"}
        status, _ = await call(toolkit, agent, "TaskCreate", arguments)
        assert status == "success"
        task_id = agent.tasks_context.tasks[0].id
        status, listing = await call(toolkit, agent, "TaskList", {})
        assert status == "success" and subject in listing
        for stage in ("in_progress", "completed"):
            status, _ = await call(toolkit, agent, "TaskUpdate", {"task_id": task_id, "status": stage})
            assert status == "success"
            status, detail = await call(toolkit, agent, "TaskGet", {"task_id": task_id})
            assert status == "success" and subject in detail and stage in detail
        status, listing = await call(toolkit, AgentState(), "TaskList", {})
        assert status == "success" and subject not in listing
    asyncio.run(exercise())


def test_four_shipped_skills_load_and_lead_to_callable_tools(tmp_path):
    skill_root = Path(__file__).resolve().parents[1] / "skills"
    examples = {
        "correction_intra_table_errors": "audit_coded_field",
        "correction_cross_table_errors": "compare_linked_values",
        "correction_entity_alignment_errors": "find_lab_alias_candidates",
        "correction_task_oriented_errors": "audit_prediction_availability",
    }
    assert {p.parent.name for p in skill_root.glob("*/SKILL.md")} == set(examples)

    async def exercise():
        toolkit = build_toolkit(tmp_path, skill_dirs=(skill_root,))
        for skill, evidence_tool in examples.items():
            agent = state()
            instructions = await toolkit.get_skill_instructions(agent.tool_context.activated_groups)
            assert f"<name>{skill}</name>" in instructions
            status, body = await call(toolkit, agent, "Skill", {"skill": skill})
            assert status == "success", body
            assert "证据要求" in body and f"`{evidence_tool}`" in body
            assert (await call(toolkit, agent, "reset_tools", {"literature": True}))[0] == "success"
            inputs, expected = CASES[evidence_tool]
            status, text = await call(toolkit, agent, evidence_tool, write_inputs(tmp_path, inputs))
            assert status == "success", text
            result = json.loads(text)["result"]
            if evidence_tool == "find_lab_alias_candidates":
                pairs = {(row["source_row"], row["reference_row"]): row for row in result["examples"]}
                assert pairs[1, 1]["conflict_fields"] == [] and pairs[1, 2]["conflict_fields"] == ["code"]
            else:
                for field, value in expected.items():
                    assert result[field] == value
    asyncio.run(exercise())


@pytest.mark.parametrize("name", sorted(CASES))
def test_real_tool_returns_evidence(tmp_path, name):
    inputs, expected = CASES[name]
    public = tmp_path / "public"
    work = tmp_path / "work"
    public.mkdir()
    work.mkdir()
    params = write_inputs(public, inputs)
    originals = {p: p.read_bytes() for p in public.iterdir()}

    async def exercise():
        toolkit = build_toolkit(work, public_read_roots=(public,))
        a = state()
        assert (await call(toolkit, a, "reset_tools", {"literature": True}))[0] == "success"
        status, text = await call(toolkit, a, name, params)
        assert status == "success", text
        body = json.loads(text)
        fn, source, origin = TOOLS[name]
        assert (body["source"], body["implementation"]) == (source, origin)
        assert body["result"] == fn(**inputs)
        for key, value in expected.items():
            assert body["result"][key] == value
    asyncio.run(exercise())
    assert {p: p.read_bytes() for p in public.iterdir()} == originals


def test_csv_contract_and_boundaries(tmp_path):
    work = tmp_path / "work"
    work.mkdir()
    secret = tmp_path / "private.csv"
    secret.write_text("obs\nprivate-marker\n")
    (work / "link.csv").symlink_to(secret)
    (work / "duplicate.csv").write_text("obs,obs\n1,2\n")
    (work / "extra.csv").write_text("obs\n1,2\n")
    (work / "big.csv").write_bytes(b"x" * (MAX_BYTES + 1))
    (work / "shape.csv").write_text("obs\n" + "1\n" * 5001)
    (work / "good.csv").write_text('obs\r\n"known, quoted\nvalue"\r\n"0"\r\n')
    async def exercise():
        toolkit = build_toolkit(work)
        a = state()
        await call(toolkit, a, "reset_tools", {"literature": True})
        for path in ("../private.csv", str(secret), "link.csv", "duplicate.csv", "extra.csv", "big.csv", "shape.csv"):
            status, text = await call(toolkit, a, "ehr_observation_mask", {"data_csv": path, "column": "obs"})
            assert status == "error", path
            assert "private-marker" not in text
        status, text = await call(toolkit, a, "ehr_observation_mask", {"data_csv": "good.csv", "column": "obs"})
        assert status == "success" and json.loads(text)["result"]["observed"] == 2
    asyncio.run(exercise())
