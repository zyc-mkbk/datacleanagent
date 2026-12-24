"""Synthetic inputs, simulated model, and the native AgentScope tools. No paid APIs."""

import asyncio
import csv
import json

import httpx
import pytest
from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel

from . import agent
from .jax import API, PHENOTYPE, SEARCH, HPOWorkspace, check_label

CODE = "HP:0003074"
LABEL = "High blood sugar"
DETAIL = API + "/terms/" + CODE
HIT = dict(id=CODE, name="Hyperglycemia", synonyms=[LABEL], definition="Synthetic definition.")
PARENT = dict(id="HP:0011015", name="Abnormal blood glucose concentration")


def jax(request):
    assert request.url.host == "ontology.jax.org" and "authorization" not in request.headers
    if request.url.path.endswith("/search"):
        assert request.url.params["page"] == "0" and request.url.params["limit"] == "10"
        return httpx.Response(200, json=dict(terms=[HIT], totalCount=1))
    assert request.url.path.startswith("/api/hp/terms/" + CODE)
    path = request.url.path.split("/")[-1]
    data = {CODE: dict(HIT, translations=[dict(language="ZH", status="OFFICIAL", name="高血糖")]),
            "parents": [PARENT], "children": [], "ancestors": [PARENT, dict(id=PHENOTYPE, name="Phenotypic abnormality")]}
    return httpx.Response(200, json=data[path])


def lookup(term=LABEL, server=jax):
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as c:
            return await agent.align(term, c, relations=True)
    return asyncio.run(run())


def test_jax_only():
    result = lookup()
    assert result["mode"] == "lookup" and "model" not in result
    assert result["hpo_id"] == CODE and result["zh"] == "高血糖"
    assert result["relations"] == {"parents": [PARENT], "children": []}
    assert [r["action"] for r in result["requests"]] == ["search", "detail", "ancestors", "parents", "children"]
    assert all(len(r["sha256"]) == 64 and r["url"].startswith(API) for r in result["requests"])


@pytest.mark.parametrize("term", ["Glucose", "Blood glucose", "Hypoglycemia", "Serum glucose"])
def test_no_inference_from_ranking_or_direction(term):
    result = lookup(term)
    assert result["status"] == "review" and not result["hpo_id"] and len(result["requests"]) == 1


def test_ambiguous_synonym():
    hits = [HIT, dict(HIT, id="HP:0011998")]
    result = lookup(server=lambda req: httpx.Response(200, json={"terms":hits,"totalCount":2}))
    assert result["status"] == "review" and not result["hpo_id"]


@pytest.mark.parametrize("condition", ["redirect", "null", "wrong", "obsolete", "ancestry", "limit", "partial"])
def test_unconfirmed_or_failed(condition):
    def server(req):
        if str(req.url) == DETAIL:
            if condition == "redirect":
                return httpx.Response(302, headers={"Location":"https://other.invalid"})
            if condition == "null":
                return httpx.Response(200, text="null")
            if condition == "wrong":
                return httpx.Response(200, json=dict(HIT, id="HP:0001943"))
            if condition == "obsolete":
                return httpx.Response(200, json=dict(HIT, obsolete=True))
            if condition == "limit":
                return httpx.Response(429, text="PRIVATE_ERROR")
        if condition == "ancestry" and req.url.path.endswith("/ancestors"):
            return httpx.Response(200, json=[])
        if condition == "partial" and req.url.path.endswith("/parents"):
            return httpx.Response(502, text="PRIVATE_ERROR")
        return jax(req)
    result = lookup(server=server)
    assert "PRIVATE_ERROR" not in str(result)
    if condition == "partial":
        assert result["hpo_id"] == CODE and result["relation_status"] == "partial"
    else:
        assert not result["hpo_id"] and result["status"] in ("review", "failed")


@pytest.mark.parametrize("term", ["", "HP:0003074", "No seizure", "Patient name", "Possible fever",
                                  "Family history of seizure", "Fever\nperson", "abc@abc", "1234"])
def test_input_restrictions(term):
    with pytest.raises(ValueError):
        check_label(term)


def test_routes_are_bound_to_item_and_seen_code():
    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(jax)) as c:
            ws = HPOWorkspace(c, LABEL)
            for url, params in [(DETAIL, {}), ("https://example.invalid", {}), (SEARCH, {"q":"Other"}),
                                (SEARCH, {"q":LABEL,"data":"opaque"}), (SEARCH+"?q=term",{}),
                                (SEARCH, {"q":LABEL,"limit":30}), ("local:table",{})]:
                assert (await ws.request(url,params))[0] == 403
            await ws.read("search")
            assert (await ws.request(DETAIL+"/parents", {}))[0] == 403
            assert (await ws.request(DETAIL.replace(CODE, "HP:0001943"), {}))[0] == 403
            assert (await ws.request(DETAIL.replace("HP:", "HP%3A"),{}))[0] == 200
            assert (await ws.request(DETAIL,{}))[0] == 200 and ws.requests[-1]["cached"]
            assert (await ws.request(DETAIL+"/children", {}))[0] == 200
            assert (await ws.request(DETAIL+"/descendants", {}))[0] == 403
    asyncio.run(run())


def test_no_negative_or_identifier_disclosure(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "OUT", tmp_path)
    monkeypatch.setattr(agent, "minimax", lambda: pytest.fail("unexpected model request"))
    real_client = httpx.AsyncClient
    sent = []
    def handler(request):
        sent.append(str(request.url))
        return jax(request)
    monkeypatch.setattr(httpx, "AsyncClient", lambda **kw: real_client(transport=httpx.MockTransport(handler), **kw))
    data = tmp_path / "terms.csv"
    data.write_text("item,phenotype,assertion\nP01,Fever,absent\nP02,Ataxia,uncertain\n"
                    "P03,Seizure,family_history\nLOCAL_KEY,Hyperglycemia,present\nP05,Hyperglycemia,present\n")
    initial = data.read_bytes()
    rows = agent.inputs(data,None)
    dest = asyncio.run(agent.run(rows, online=False, relations=False))
    assert len(sent) == 3 and all(label not in str(sent) for label in ("Fever","Ataxia","Seizure","LOCAL_KEY"))
    assert data.read_bytes() == initial
    with (dest / "mapping.csv").open(encoding="utf-8-sig") as f:
        results = list(csv.DictReader(f))
    assert [r["status"] for r in results] == ["skipped"]*3+["suggested"]*2
    assert all((dest / r["evidence"]).exists() for r in results)
    data.write_text("item,phenotype,assertion,subject_id\nK,Fever,present,12345\n")
    with pytest.raises(ValueError):
        agent.inputs(data,None)


def simulate(real_api=False, fake_code=CODE):
    script = f"""import requests, json, os
base={API!r}
q=json.load(open('item.json'))['term']
assert 'MINIMAX_API_KEY' not in os.environ
rows=requests.get(base+'/search',params={{'q':q,'page':0,'limit':10}}).json()['terms']
print(rows[0]['id'])
term=requests.get(base+'/terms/'+rows[0]['id']).json()
print(term['name'])
"""
    steps = [
        ("TaskCreate", {"subject":"Map term", "description":"Check evidence"}),
        ("TaskList",{}), ("TaskGet",{"task_id":"1"}), ("Read",{"file_path":"/work/item.json"}),
        ("Write",{"file_path":"/work/check.py","content":script}), ("Read",{"file_path":"/work/check.py"}),
        ("Edit",{"file_path":"/work/check.py","old_string":"print(term['name'])","new_string":"print(term['id'],term['name'])"}),
        ("Glob",{"pattern":"**/*.py"}), ("Grep",{"pattern":"requests","output_mode":"content"}),
        ("Bash",{"command":"python check.py"}), ("TaskUpdate",{"task_id":"1","status":"completed"}),
        ("GenerateStructuredOutput",dict(status="mapped",code=fake_code,reason="Mock result"))]
    sent = []

    def model_reply(req):
        assert req.url.host == "model.invalid"
        payload = json.loads(req.content)
        sent.append(payload["messages"])
        name, arguments = steps[len(sent)-1]
        call = dict(id=f"t{len(sent)}", type="function", function=dict(name=name,arguments=json.dumps(arguments)))
        message = dict(role="assistant",content=None,tool_calls=[call])
        return httpx.Response(200,json=dict(id="fake",object="chat.completion",model="offline",created=1,
            choices=[dict(index=0,message=message,finish_reason="tool_calls")],
            usage=dict(prompt_tokens=2,completion_tokens=5,total_tokens=7)))

    async def run():
        async with (httpx.AsyncClient(transport=None if real_api else httpx.MockTransport(jax),trust_env=False,
                                     follow_redirects=False,timeout=15) as c,
                    httpx.AsyncClient(transport=httpx.MockTransport(model_reply)) as m):
            model = OpenAIChatModel(model="offline",stream=False,max_retries=0,
                       credential=OpenAICredential(api_key="dummy",base_url="https://model.invalid/v1"),
                       client_kwargs={"http_client":m, "max_retries":0})
            return await agent.align(LABEL,c,model,relations=True)
    result = asyncio.run(run())
    assert set(result["tools"]) == agent.NATIVE - {"Skill"}
    assert not result["skill_read"] and result["scripts"][0]["exit_code"] == 0
    assert result["registered_skills"] == {} and result["skills_read"] == []
    assert [row["name"] for row in result["calls"]] == [name for name, _ in steps]
    assert all(row["state"]=="success" for row in result["calls"])
    assert CODE in str(sent[-1]) and all("LOCAL_KEY" not in str(r) for r in sent)
    return result


def test_real_tools_and_mock_backend(mac_sandbox):
    result = simulate()
    assert result["hpo_id"] == CODE and result["relation_status"] == "complete"
    assert [event["source"] for event in result["requests"]] == ["agent"]*2 + ["host"]*3


def test_hallucinated_decision_rejected(mac_sandbox):
    result = simulate(fake_code="HP:0001943")
    assert result["status"] == "review" and not result["hpo_id"]


def test_avoid_duplicate_evidence_on_mac(tmp_path):
    data = tmp_path / "ids.csv"
    data.write_text("item,phenotype,assertion\nA,Fever,present\na,Seizure,present\n")
    with pytest.raises(ValueError):
        agent.inputs(data, None)


def test_all_skipped_never_load_a_model(monkeypatch, tmp_path):
    monkeypatch.setattr(agent, "OUT", tmp_path)
    monkeypatch.setattr(agent, "minimax", lambda: pytest.fail("No positive term to send"))
    d = asyncio.run(agent.run([("P01","Fever","absent")], online=True, relations=True))
    summary = json.loads((d/"summary.json").read_text())
    assert summary["model_requests"] == summary["jax_responses"] == 0
    assert summary["statuses"] == {"skipped":1}


def test_only_original_document_skills_remain():
    from .runtime import SKILLS, NOTE_SKILLS
    assert {p.parent.name for p in SKILLS.rglob("SKILL.md")} == set(NOTE_SKILLS)
    assert "Skill" not in agent.PROMPT
