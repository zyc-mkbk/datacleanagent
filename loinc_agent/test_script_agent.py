"""Exercise the real AgentScope file tools and isolated Python with both servers simulated."""

import asyncio
import json

import httpx
import pytest
from agentscope.credential import OpenAICredential
from agentscope.model import OpenAIChatModel

from . import script_agent as runner
from .script_workspace import ScriptWorkspace, SEARCH, LOOKUP, EXPAND, VALIDATE, SYSTEM
from .test_agent import LAB, CODE, official


def test_outbound_and_read_only_boundaries():
    async def run():
        ws = ScriptWorkspace(None, *runner.project_data(LAB))
        assert set(ws.snapshot()) == {"/work/item.json", "/work/context.json"}
        assert b"LOCAL_IDENTIFIER" not in b"".join(ws.snapshot().values())
        for path in ("/work/context.json", "/work/ITEM.json", "/work/.runner.py"):
            with pytest.raises(PermissionError):
                await ws.write_file(path, b"test")
        for url, params in [
            (SEARCH + "?query=x", {"query": "Glucose"}),
            ("https://other.invalid", {"query": "Glucose"}),
            (SEARCH, {"query": "Glucose patient 123"}),
            (SEARCH, {"query": "Glucose", "rows": 100}),
            (SEARCH, {"query": "Glucose", "anything": "private"}),
            (EXPAND, {"filter": "Glucose", "url": "https://other.invalid"}),
            (LOOKUP, {"code": CODE, "system": SYSTEM}),  # Not returned yet
            (VALIDATE, {"url": SYSTEM, "code": CODE}),
        ]:
            assert (await ws.request(url, params))[0] == 403
        for cmd in ["python -c 'print(0)'", "python ../x.py", "python .runner.py", "cat /etc/passwd"]:
            assert (await ws.exec_shell(["/bin/sh", "-c", cmd])).exit_code != 0
        assert not ws.verified(CODE)
    asyncio.run(run())


def test_no_authenticated_redirect_or_error_body():
    def server(req):
        assert req.url.host == "loinc.regenstrief.org"
        return httpx.Response(302, text="PRIVATE_ERROR", headers={"Location": "https://other.invalid"})

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server), follow_redirects=True) as client:
            ws = ScriptWorkspace(client, *runner.project_data(LAB))
            status, data = await ws.request(SEARCH, {"query": "Glucose"})
            assert status == 502 and "PRIVATE_ERROR" not in str(data)
            assert ws.requests[0]["http"] == 302 and not ws.seen
    asyncio.run(run())


def test_cached_results_are_scoped_to_one_item_and_rejected_on_version_change():
    calls = []

    def server(request):
        calls.append(request.url.host)
        resp = official(request)
        if request.url.host == "fhir.loinc.org":
            data = resp.json()
            data["parameter"][1]["valueString"] = "3.00"
            return httpx.Response(200, json=data)
        return resp

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            a, b = (ScriptWorkspace(client, *runner.project_data(LAB)) for _ in range(2))
            for _ in range(2):
                assert (await a.request(SEARCH, {"query": "Glucose"}))[0] == 200
            assert len(calls) == 1 and a.requests[-1]["cached"] and not b.seen
            p = {"code": CODE, "system": SYSTEM}
            assert (await b.request(LOOKUP, p))[0] == 403 and len(calls) == 1
            assert (await a.request(LOOKUP, p))[0] == 502 and not a.verified(CODE)
    asyncio.run(run())


def test_sandbox_only_sends_approved_parameters_and_no_secrets(mac_sandbox, tmp_path, monkeypatch):
    monkeypatch.setenv("LOINC_PASSWORD", "SENTINEL")
    private = tmp_path / "private.txt"
    private.write_text("SENTINEL")
    script = f"""import os, requests, socket
assert 'LOINC_PASSWORD' not in os.environ
for operation in (lambda: open({str(private)!r}).read(),
                  lambda: socket.create_connection(('127.0.0.1',9), timeout=0.5)):
    try:
        operation()
    except PermissionError:
        pass
    else:
        raise AssertionError('unexpected access')
assert requests.get('https://other.invalid/',params={{'query':'Glucose'}}).status_code == 403
reply=requests.get({SEARCH!r},params={{'query':'Glucose'}},headers={{'X-Marker':'script'}})
assert reply.status_code==200 and 'SENTINEL' not in reply.text
print('ok')"""

    def handler(request):
        assert 'X-Marker' not in request.headers
        response = official(request)
        response.headers["X-Private"] = "SENTINEL"
        return response

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as client:
            ws = ScriptWorkspace(client, *runner.project_data(LAB))
            await ws.write_file("/work/check.py", script.encode())
            result = await ws.exec_shell(["/bin/sh", "-c", "python check.py"])
            assert result.ok() and result.stdout.strip() == b"ok", result.stderr
            assert [e["action"] for e in ws.requests] == ["blocked", "search"]
    asyncio.run(run())


def test_expansion_validation_and_inactive_codes():
    def server(req):
        if req.url.path.endswith("/$expand"):
            return httpx.Response(200, json={"version": "2.83", "expansion": {"contains": [
                {"code": CODE, "system": SYSTEM}, {"code": "LG1-2", "system": SYSTEM}]}})
        if req.url.path.endswith("/$validate-code"):
            return httpx.Response(200, json={"parameter": [{"name": "active", "valueBoolean": False}]})
        return official(req)

    async def run():
        async with httpx.AsyncClient(transport=httpx.MockTransport(server)) as client:
            ws = ScriptWorkspace(client, *runner.project_data(LAB))
            assert (await ws.request(EXPAND, {"url": SYSTEM + "/vs", "filter": "Glucose Urine"}))[0] == 200
            assert ws.seen == {CODE} and not ws.verified(CODE)
            await ws.request(LOOKUP, {"code": CODE, "system": SYSTEM})
            assert ws.verified(CODE)
            await ws.request(VALIDATE, {"code": CODE, "url": SYSTEM})
            assert not ws.verified(CODE)
    asyncio.run(run())


def test_native_only_agent_writes_and_runs_code(mac_sandbox, monkeypatch):
    monkeypatch.setenv("LOINC_PASSWORD", "ENV_SENTINEL")
    script = f"""import json, os, requests
assert set(os.environ).isdisjoint({{'LOINC_USERNAME','LOINC_PASSWORD','MINIMAX_API_KEY'}})
assert json.load(open('context.json'))['units'] == ['mg/dL']
q=json.load(open('item.json'))['label']
r=requests.get({SEARCH!r},params={{'query':q}})
r.raise_for_status()
c=r.json()['Results'][0]['LOINC_NUM']
b=requests.get({LOOKUP!r},params={{'code':c,'system':{SYSTEM!r}}})
print('official-data',b.json()['parameter'][0]['valueString'])"""
    steps = iter([
        ("Skill", {"skill": "mapping-loinc"}),
        ("Write", {"file_path": "/work/example.py", "content": script}),
        ("Bash", {"command": "python example.py"}),
        ("GenerateStructuredOutput", dict(status="mapped", code=CODE, reason="模拟证据",
                                          missing="", context_effect="单位一致")),
    ])
    history = []

    def model_endpoint(req):
        body = json.loads(req.content)
        history.append(body)
        name, args = next(steps)
        call = dict(id=f"t{len(history)}", type="function", function=dict(name=name, arguments=json.dumps(args)))
        msg = dict(role="assistant", content=None, tool_calls=[call])
        return httpx.Response(200, json=dict(id="test", model="mock", created=1, object="chat.completion",
            choices=[dict(index=0, message=msg, finish_reason="tool_calls")],
            usage=dict(prompt_tokens=2, completion_tokens=4, total_tokens=6)))

    def endpoint(req):
        assert req.headers.get("Authorization", "").startswith("Basic ")
        return official(req)

    async def run():
        async with (httpx.AsyncClient(transport=httpx.MockTransport(model_endpoint)) as m,
                    httpx.AsyncClient(transport=httpx.MockTransport(endpoint), auth=("LOCAL_LOGIN", "LOCAL_PW")) as c):
            model = OpenAIChatModel(model="mock", stream=False, max_retries=0,
                credential=OpenAICredential(api_key="mock", base_url="https://model.invalid/v1"),
                client_kwargs={"http_client": m, "max_retries": 0})
            return await runner.decide(model, c, LAB)

    r = asyncio.run(run())
    assert r["model_requests"] == len(history) == 4
    assert all({t["function"]["name"] for t in p["tools"]} == runner.NATIVE for p in history)
    assert not any(v in str(history) + str(r) for v in ("LOCAL_LOGIN", "LOCAL_PW", "LOCAL_IDENTIFIER",
        "ENV_SENTINEL", "12345678", "search_loinc", "lookup_loinc", "get_lab_context"))
    assert r["calls"][0]["openmed_read"]
    assert r["scripts"][0]["exit_code"] == 0 and r["scripts"][0]["requests"] == 2
    assert "official-data Glucose" in str(history[-1]) and r["verified_code"] == CODE
    assert "demo_scripts" not in r
