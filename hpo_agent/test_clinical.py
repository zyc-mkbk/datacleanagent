"""Contract tests use only synthetic sections, mock generation and no paid models."""
import asyncio
import hashlib
import json
import sys

import httpx
import pytest
from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel
from agentscope.skill import LocalSkillLoader

from . import agent, clinical, ontology
from .jax import API, PHENOTYPE
from .runtime import NOTE_SKILLS, SKILLS

PINNED = {
    "segmenting-clinical-sections": "8de3882a219300384725364f70f1000bd2e5920b",
    "extracting-clinical-entities": "1c97181bc7e6a3551d43e797afd504f8cad8ee3d",
    "resolving-clinical-context": "abe7e525ea81d5bf1059c7735aea7c3325f2e559",
}
CODE = "HP:0100749"
PAIN = "HP:0012531"


def test_native_skills_pinned():
    assert set(NOTE_SKILLS) == PINNED.keys()
    for name, sha in PINNED.items():
        raw = (SKILLS / name / "SKILL.md").read_bytes()
        assert hashlib.sha1(b"blob " + str(len(raw)).encode() + b"\0" + raw).hexdigest() == sha
        loaded = asyncio.run(LocalSkillLoader(str(SKILLS/name)).list_skills())
        assert [x.name for x in loaded] == [name]


def mention(phrase, tag="present", key="S01", quote=None):
    return clinical.Mention(section=key, phrase=phrase, quote=quote or phrase, assertion=tag)


def evaluate(text, *items, reads=("S01",)):
    ws = clinical.NoteWorkspace(text)
    ws.reads += list(reads)
    g, issues = clinical.ground(ws, clinical.Findings(mentions=items))
    return {term:clinical.eligibility(rows) for term,rows in g.items()}, dict(issues)


def test_proof_before_code():
    text = "Hospital course: She reported chest pain.\nFamily History: Fever."
    tags, issues = evaluate(text, mention("chest pain"), mention("painful"), mention("ain"),
                            mention("Fever",key="S02"))
    assert tags == {"chest pain":"candidate"}
    assert issues == {"unseen_section":1,"unsupported_span":2}
    assert evaluate("HPI: Cough. Cough.",mention("Cough"))[1] == {"unsupported_span":1}
    assert evaluate("HPI: Cough.",mention("Cough"),mention("Cough")) == ({"cough":"candidate"},{})


@pytest.mark.parametrize("text,out",[
    ("Hospital course: She had fever.","candidate"),
    ("Hospital course: She denied fever.","conflict"),
    ("Family History: Father had fever.","review"),
    ("HPI: Father had fever.","review"),
    ("Past medical history: fever.","review"),
    ("HPI: Cannot rule out fever.","conflict"),
    ("Discharge Instructions: Watch for fever.","review"),
    ("Discharge medications: For fever.","review"),
    ("HPI: She had fever.\nHospital course: no fever.","conflict"),
])
def test_override_including_unread_negative(text,out):
    assert evaluate(text,mention("fever")) == ({"fever":out},{})


def test_private_workspace():
    async def check():
        w=clinical.NoteWorkspace("HPI: PrivateToken")
        assert b"PrivateToken" not in b"".join(w.snapshot().values())
        with pytest.raises(PermissionError):
            await w.write_file("/work/S01.txt",b"rewrite")
        assert (await w.request(API, {}))[0] == 403
        for p in ({"view":"../other.txt"},{"view":"S01","x":"private"},{"view":["S01"]},None):
            assert (await w.local_query(p))[0] == 403
        assert not w.reads
        assert (await w.local_query({"view":"S01"}))[1][0]["text"] == 'PrivateToken'
        assert await w.read_file("/work/S01.txt") == b"PrivateToken"
    asyncio.run(check())


@pytest.mark.parametrize("args",[
    ["--k29-minimax","1","--max-requests","0"], ["--k29-minimax","1","--max-requests","97"],
    ["--demo-note","--online","--max-requests","8"],
    ["--k29-minimax","1","--online"], ["--k29-minimax","1","--local-model","x"],
    ["--k29-minimax","1","--local-port","7700"], ["--k29-minimax","1","--k29-agent","1"],
    ["--k29-minimax","1","--csv","notes.csv"], ["--k29-minimax","1","--demo-note"],
    ["--k29-minimax","1","custom"], ["--k29-minimax","0"], ["--k29-minimax","1","--catalog","x"],
    ["--online","--include-icd"], ["--k29-notes","--include-icd"],
    ["--demo-note","--lookup"], ["--online","--demo-note","local-text"],
    ["--demo-note","--online","--csv","records.csv"], ["--demo-note","--online","--local-port","9999"],
    ["--k29-agent","1","--online"], ["--k29-agent","1","--local-model","test"],
    ["--k29-agent","1","--local-model","test","--local-port","7777","--demo-note"],
    ["--k29-agent","1","--local-model","test","--local-port","7777","--csv","notes.csv"],
    ["--k29-agent","0","--local-model","test","--local-port","7777"],
])
def test_isolate_cli(monkeypatch,args):
    monkeypatch.setattr(clinical,"minimax",lambda: pytest.fail("external model"))
    monkeypatch.setattr(clinical,"k29_record",lambda n:pytest.fail("unexpected K29 read"))
    monkeypatch.setattr(sys,"argv",["dataclean hpo",*args])
    with pytest.raises(SystemExit) as exc:
        agent.cli()
    assert exc.value.code==2


def test_local_redirects_rejected():
    async def check():
        model = clinical.local_model("in-process-test",9301)
        try:
            check_url = model.client._client.event_hooks["request"][0]
            await check_url(httpx.Request("POST","http://127.0.0.1:9301/v1/chat/completions"))
            for u in ("https://example.org","http://127.0.0.1:80/v1/chat/completions","http://127.0.0.1:9301/v1/other"):
                with pytest.raises(ValueError):
                    await check_url(httpx.Request("POST",u))
        finally:
            await model.client.close()
    asyncio.run(check())


@pytest.fixture
def snapshot(tmp_path,monkeypatch):
    obo = tmp_path/"mini.obo"
    obo.write_text(f"""data-version: {ontology.RELEASE}

[Term]
id: {PHENOTYPE}
name: Phenotypic abnormality

[Term]
id: {PAIN}
name: Pain
is_a: {PHENOTYPE} ! Phenotypic abnormality

[Term]
id: {CODE}
name: Chest pain
def: "Synthetic definition." []
synonym: "Thoracic pain" EXACT []
synonym: "Chest discomfort" RELATED []
is_a: {PAIN} ! Pain

[Term]
id: HP:9999999
name: Chest pain
is_obsolete: true
""")
    with pytest.raises(ValueError):
        ontology.Ontology(obo)
    monkeypatch.setattr(ontology,"OBO_SHA",hashlib.sha256(obo.read_bytes()).hexdigest())
    return ontology.Ontology(obo)


def test_snapshot(snapshot):
    assert snapshot.fetch("search","","thoracic pain")["totalCount"]==1
    assert snapshot.fetch("search","","chest discomfort")["totalCount"]==0
    result=asyncio.run(agent.align("chest pain",None,relations=True,snapshot=snapshot))
    assert result["status"]=="suggested" and result['hpo_id']==CODE
    assert not any("url" in r or "http" in r for r in result["requests"])
    assert PHENOTYPE in result["ancestor_ids"] and result["relations"]["parents"][0]["id"] == PAIN


def scripted_api(request):
    term=dict(id=CODE,name="Chest pain",synonyms=[],definition="Synthetic definition.")
    assert request.url.host=="ontology.jax.org"
    if request.url.path.endswith("/search"):
        assert request.url.params["q"]=="chest pain"
        return httpx.Response(200,json={"terms":[term],"totalCount":1})
    word=request.url.path.split("/")[-1]
    return httpx.Response(200,json={CODE:term,"parents":[dict(id=PAIN,name="Pain")],
                                    "children":[],"ancestors":[dict(id=PHENOTYPE,name="Phenotypic abnormality")]}[word])


async def exercise(dest,snapshot=None,live_jax=False, minitest=None):
    script=f"""import json, requests
url = {API!r}
term = json.load(open('item.json'))['term']
id = requests.get(url+'/search',params={{'q':term}}).json()['terms'][0]['id']
print(requests.get(url+'/terms/'+id).json()['name'])
print(requests.get(url+'/terms/'+id+'/parents').json())
"""
    steps = [("Skill",dict(skill=name)) for name in NOTE_SKILLS]
    steps += [("Read",dict(file_path=f"/work/S0{i}.txt")) for i in (1,2)]
    steps += [("Write",dict(file_path="/work/read.py",content="from local_tables import read_csv\nprint(read_csv('S03'))")),
              ("Bash",dict(command="python read.py"))]
    examples = [mention("chest pain"),mention("fever","absent"),mention("seizures","family_history","S02"),
                mention("vomiting","instruction","S03")]
    steps += [("GenerateStructuredOutput",{"mentions":[x.model_dump() for x in examples]}),
              ("Write",dict(file_path="/work/get.py",content=script)), ("Bash",dict(command="python get.py")),
              ("GenerateStructuredOutput",dict(status="mapped",code=CODE,reason="Synthetic result"))]
    requests=[]
    host = "127.0.0.1" if snapshot else "model.invalid"
    if minitest:
        host="api.minimaxi.com"
    def reply(req):
        assert req.url.host == host
        messages = json.loads(req.content)["messages"]
        requests.append(messages)
        name,args=steps[len(requests)-1]
        if len(requests)==8:
            assert "mother had seizures" in str(messages) and "if vomiting" in str(messages)
        if len(requests)>=9:
            assert "mother had seizures" not in str(messages)
        call=dict(id=f"c{len(requests)}",type="function",function=dict(name=name,arguments=json.dumps(args)))
        return httpx.Response(200,json=dict(id="fake",object="chat.completion",model="offline",created=1,
            choices=[dict(index=0,finish_reason="tool_calls",message=dict(role="assistant",content=None,tool_calls=[call]))],
            usage=dict(prompt_tokens=2, completion_tokens=4, total_tokens=6)))
    if minitest:
        # Directly exercise the production adapter. Keep both credentials and responses fictional.
        import config_loader
        minitest.setattr(config_loader, "get_agent_config", lambda: dict(
            model=clinical.MODEL, base_url=clinical.ENDPOINT, api_keys=["example-a","example-b"]))
        for k in ("MINIMAX_API_KEY","DCA_MODEL_CONFIG","DCA_SKIP_LOCAL_MODEL_CONFIG"):
            minitest.delenv(k,raising=False)
        auth=[]
        async def send(transport,req):
            auth.append(req.headers["authorization"])
            if len(auth)==1:
                return httpx.Response(429,json={"error":{"message":"busy"}})
            return reply(req)
        minitest.setattr(httpx.AsyncHTTPTransport,"handle_async_request",send)
        model=clinical.minimax(project_only=True)
        try:
            report=await clinical.process(clinical.DEMO,model,None,dest,relations=True,snapshot=snapshot,
                                          record=1,use_minimax=True)
        finally:
            await model.client.close()
        assert auth==["Bearer example-a"]+["Bearer example-b"]*len(steps)
        assert report["mode"]=="minimax_note_agent"
        assert report["icd_enabled"] is False
        assert len(report["key_switches"])==1
        assert not any(k in (dest/"summary.json").read_text() for k in ("example-a","example-b"))
    else:
        async with (httpx.AsyncClient(transport=httpx.MockTransport(reply)) as m,
                    httpx.AsyncClient(transport=None if live_jax else httpx.MockTransport(scripted_api),
                                      trust_env=False,timeout=15) as c):
            model=OpenAIChatModel(model="offline",stream=False,max_retries=0,
                    credential=OpenAICredential(api_key="synthetic",base_url=f"https://{host}/v1"),
                    client_kwargs={"http_client":m, "max_retries":0})
            report=await clinical.process(clinical.DEMO,model,c if snapshot is None else None,dest,
                relations=True, snapshot=snapshot,record=1 if snapshot is not None else None)
    assert report["status"]=="complete" and report["model_requests"]==len(requests)+bool(minitest) and len(requests)==len(steps)
    assert report["statuses"]=={"suggested":1,"excluded":3}
    assert set(report["skills_read"])==set(NOTE_SKILLS)
    entry=json.loads((dest/"evidence/P001.json").read_text())
    assert entry["registered_skills"] == {} and entry["skills_read"] == []
    assert "Skill" not in entry["tools"] and not entry["skill_read"]
    assert report["extraction"]["section_reads"] == ["S01","S02","S03"]
    assert all(x["state"]=="success" for x in report["extraction"]["calls"])
    kb=json.loads((dest/"knowledge.json").read_text())
    assert kb[CODE]["agent_relations"]==["parents"] and kb[CODE]["relations"]["parents"][0]["id"]==PAIN
    assert {r["source"] for r in kb[CODE]["sources"]}=={"host","agent"}
    for f in dest.rglob("*"):
        if f.is_file():
            assert "mother had seizures" not in f.read_text()
            if snapshot is not None:
                assert "vomiting" not in f.read_text()
    return report


def test_full_demo_with_native_tools(mac_sandbox,tmp_path):
    assert asyncio.run(exercise(tmp_path))["jax_responses"]==5


def test_local_native_tools(mac_sandbox,tmp_path,snapshot):
    assert asyncio.run(exercise(tmp_path,snapshot))["jax_responses"]==0


def test_context_is_bounded(tmp_path):
    table = tmp_path / "diagnoses.csv"
    table.write_text("subject_id,hadm_id,icd_code,icd_version,extra\n"
                     "1,2,A,10,restricted\n1,2,A,10,restricted\n2,2,B,10,X\n1,3,C,9,Y\n1,2,X,0,Z\n")
    pins = {table.name:hashlib.sha256(table.read_bytes()).hexdigest()}
    context = clinical.Admission(tmp_path, dict(subject_id="1",hadm_id="2"),pins)
    unlinked = clinical.Admission(tmp_path, dict(subject_id="",hadm_id=""),pins)
    assert not unlinked.tables
    with pytest.raises(ValueError):
        context.lookup("../diagnoses.csv")
    w = clinical.NoteWorkspace(clinical.DEMO, context)
    assert asyncio.run(w.local_query({"view":table.name})) == (200,[dict(icd_code="A",icd_version="10")])
    assert asyncio.run(w.local_query({"view":table.name, "hadm_id":"3"}))[0]==403
    assert asyncio.run(clinical.NoteWorkspace(clinical.DEMO).local_query({"view":table.name}))[0]==403
    table.write_text("changed")
    with pytest.raises(ValueError):
        clinical.Admission(tmp_path,dict(subject_id="1",hadm_id="2"),pins).lookup(table.name)


def test_section_batches_are_complete_and_read_only():
    ws = clinical.NoteWorkspace("HPI: This is a synthetic text.\n"*24)
    assert len(ws.parts)==24 and len(ws.index["batches"])==3
    assert not ws.reads
    for group, keys in ws.index["batches"].items():
        part = asyncio.run(ws.read_file(f"/work/{group}.txt")).decode()
        for key in keys:
            assert f"[{key}]" in part
    assert list(ws.parts)==ws.reads
    with pytest.raises(PermissionError):
        asyncio.run(ws.write_file("/work/b01.txt",b"rewrite"))


def test_online_note_inputs_are_fixed(tmp_path,snapshot):
    for text,kw in [("any other note",{}),(clinical.DEMO,dict(context=object())),
                    (clinical.DEMO,dict(record=1)),(clinical.DEMO,dict(record=1,snapshot=snapshot))]:
        with pytest.raises(ValueError):
            asyncio.run(clinical.process(text, None, object(), tmp_path, relations=False, **kw))


def test_hard_request_limit(tmp_path,monkeypatch):
    async def calls():
        sent=[]
        async def test_extract(text, model, audit, context):
            for _ in range(25):
                await model.client._client.post("https://model.invalid/v1/chat/completions",json={})
        monkeypatch.setattr(clinical,"extract",test_extract)
        def handler(req):
            sent.append(req.url.host)
            return httpx.Response(200,json={})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            model=OpenAIChatModel(model="offline",stream=False,max_retries=0,
                credential=OpenAICredential(api_key="synthetic",base_url="https://model.invalid/v1"),
                client_kwargs={"http_client":client, "max_retries":0})
            with pytest.raises(ValueError):
                await clinical.process(clinical.DEMO, model, None, tmp_path, relations=False)
            assert len(sent)==24
        summary=json.loads((tmp_path/"summary.json").read_text())
        assert summary["status"]=="failed" and summary["model_requests"]==24
    asyncio.run(calls())


def test_minimax_with_native_tools(mac_sandbox, tmp_path, snapshot, monkeypatch):
    report = asyncio.run(exercise(tmp_path, snapshot, minitest=monkeypatch))
    assert report["jax_responses"] == 0
    assert report["request_limit"] == 96


def test_mask_offsets():
    text = "12345678-DS-7 23456789 f@example.com (000) 000-0000 2019-02-03 fever"
    masked = clinical.mask_note(dict(text=text, note_id="12345678-DS-7", hadm_id="23456789"))
    assert len(masked) == len(text)
    assert masked.split()[-1] == "fever"
    assert not masked[:-5].replace("_","").strip()


@pytest.mark.parametrize("icd", [False,True])
def test_cli_minimax_uses_project_keys_and_only_requested_context(monkeypatch,tmp_path,snapshot,icd):
    from types import SimpleNamespace
    context = object()
    async def close():
        pass
    def record(n,*,mask):
        assert mask and n==1
        return clinical.DEMO, "pin", context
    def create(*,project_only):
        assert project_only
        return SimpleNamespace(client=SimpleNamespace(close=close))
    calls=[]
    async def process(text,model,client,dest,**kw):
        assert client is None and kw["use_minimax"] and kw["snapshot"] is snapshot
        assert kw["relations"] and kw["record"]==1 and kw["source_hash"]=="pin" and kw["max_requests"]==77
        assert kw["context"] is (context if icd else None)
        calls.append(True)
        return {"status":"complete"}
    monkeypatch.setattr(clinical,"OUT",tmp_path)
    monkeypatch.setattr(clinical,"Ontology",lambda:snapshot)
    monkeypatch.setattr(clinical,"k29_record",record)
    monkeypatch.setattr(clinical,"minimax",create)
    monkeypatch.setattr(clinical,"process",process)
    monkeypatch.setattr(sys,"argv",["dataclean hpo","--k29-minimax","1","--relations","--max-requests","77"]+
                        (["--include-icd"] if icd else []))
    agent.cli()
    assert calls==[True]


@pytest.mark.parametrize("mode",["cap","smaller_cap","other_host","other_model","other_path"])
def test_clinical_request_scope(tmp_path,monkeypatch,snapshot,mode):
    async def calls():
        sent=[]
        async def test_extract(text, model, audit, context):
            url=clinical.ENDPOINT+"/chat/completions"
            if mode=="other_host":
                url="https://wrong.invalid/v1/chat/completions"
            if mode=="other_path":
                url+="?x=1"
            for _ in range(97):
                await model.client._client.post(url,json={"model":"different" if mode=="other_model" else clinical.MODEL})
        monkeypatch.setattr(clinical,"extract",test_extract)
        def handler(req):
            sent.append(req.url.host)
            return httpx.Response(200,json={})
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), trust_env=False) as client:
            model=OpenAIChatModel(model=clinical.MODEL,stream=False,max_retries=0,
                credential=OpenAICredential(api_key="synthetic",base_url=clinical.ENDPOINT),
                client_kwargs={"http_client":client, "max_retries":0})
            with pytest.raises(ValueError):
                await clinical.process(clinical.DEMO, model, None, tmp_path, relations=False, snapshot=snapshot,
                                       record=1, use_minimax=True, max_requests=77 if mode=="smaller_cap" else None)
            assert len(sent)=={"cap":96,"smaller_cap":77}.get(mode,0)
        summary=json.loads((tmp_path/"summary.json").read_text())
        assert summary["status"]=="failed" and summary["model_requests"]==len(sent)
    asyncio.run(calls())


def test_unavailable_keys_stop_the_note(tmp_path, monkeypatch, snapshot):
    from types import SimpleNamespace
    attempts=[]
    async def extract(text, model, audit, context):
        audit.update(skill_read=True, skills_read=list(NOTE_SKILLS), section_reads=["S01"],
                     unvisited=[], rejected={})
        return {k:[dict(assertion="present",context="candidate")] for k in ("fever","cough")}
    async def unavailable(term,*args,**kw):
        attempts.append(term)
        return {"status":"failed","error":"AllApiKeysRateLimitedError"}
    monkeypatch.setattr(clinical,"extract",extract)
    monkeypatch.setattr(clinical,"align",unavailable)
    async def run():
        async with httpx.AsyncClient(trust_env=False) as client:
            api=SimpleNamespace(_client=client,base_url=clinical.ENDPOINT)
            model=SimpleNamespace(client=api,model=clinical.MODEL)
            return await clinical.process(clinical.DEMO,model,None,tmp_path,relations=False,
                                          snapshot=snapshot,record=1,use_minimax=True)
    report=asyncio.run(run())
    assert report["status"]=="partial" and report["statuses"]=={"failed":1,"not_run":1}
    assert attempts==["fever"]


def test_budget_is_not_a_provider_failure(monkeypatch, tmp_path, snapshot):
    import config_loader
    from agentscope.message import UserMsg
    monkeypatch.setattr(config_loader, "get_agent_config", lambda: dict(
        model=clinical.MODEL, base_url=clinical.ENDPOINT, api_keys=["fake1","fake2"]))
    for key in ("MINIMAX_API_KEY","DCA_MODEL_CONFIG","DCA_SKIP_LOCAL_MODEL_CONFIG"):
        monkeypatch.delenv(key,raising=False)
    sent=[]
    async def fake(transport,request):
        sent.append(request.url.host)
        return httpx.Response(200, json=dict(id="test",object="chat.completion",created=1,
            model=clinical.MODEL,choices=[dict(index=0,finish_reason="stop",
            message=dict(role="assistant",content="test"))]))
    async def extract(text,model,audit,context):
        audit.update(skill_read=True,skills_read=list(NOTE_SKILLS),section_reads=["S01"],unvisited=[],rejected={})
        return {k:[dict(assertion="present",context="candidate")] for k in ("cough","fever")}
    async def actions(ws,model,log,relations):
        for _ in range(2):
            await model(messages=[UserMsg(name="user",content="fictional")])
        pytest.fail("model limit was ignored")
    monkeypatch.setattr(httpx.AsyncHTTPTransport,"handle_async_request",fake)
    monkeypatch.setattr(clinical,"extract",extract)
    monkeypatch.setattr(agent,"ask_agent",actions)
    async def run():
        model=clinical.minimax(project_only=True)
        try:
            return await clinical.process(clinical.DEMO, model, None, tmp_path, relations=True, record=1,
                                          snapshot=snapshot, use_minimax=True, max_requests=1)
        finally:
            await model.client.close()
    report=asyncio.run(run())
    assert len(sent)==report["model_requests"]==1
    assert report["status"]=="partial" and report["stop_reason"]=="budget_limit"
    assert report["statuses"]=={"budget_limit":2} and report["key_switches"]==[]
