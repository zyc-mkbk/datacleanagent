"""Exercise the real model adapter with fake credentials and an in-memory HTTP transport."""
import asyncio
import json

import httpx
import pytest
from agentscope.message import Msg, TextBlock
from lib.agent_runtime import AllApiKeysRateLimitedError
from lib.terminology import runtime
from . import agent as loinc


@pytest.fixture
def settings(tmp_path,monkeypatch):
    f=tmp_path/"credentials.yaml"
    f.write_text("react_planner:\n  api_keys: [' ', 'slot-a', ' slot-a ', 'slot-b']\n")
    monkeypatch.setenv("DCA_MODEL_CONFIG",str(f))
    monkeypatch.delenv("DCA_SKIP_LOCAL_MODEL_CONFIG",raising=False)
    monkeypatch.delenv("MINIMAX_API_KEY",raising=False)
    monkeypatch.setenv("OPENAI_API_KEY","unrelated")
    monkeypatch.setenv("OPENAI_API_BASE","https://unrelated.invalid/v1")
    return f


def install_transport(monkeypatch, status, slots):
    async def send(self, req):
        assert str(req.url)==loinc.ENDPOINT+"/chat/completions"
        assert json.loads(req.content)["model"]=="MiniMax-M3"
        bearer=req.headers["authorization"]
        slot={"Bearer slot-a":1,"Bearer slot-b":2,"Bearer manual":3}[bearer]
        slots.append(slot)
        if slot==1 or status=="all":
            code=429 if status=="all" else status
            return httpx.Response(code,json={"error":{"message": "test "+bearer}},
                                  headers={"location":"https://unrelated.invalid/hop"})
        return httpx.Response(200,json={"id":"fake","object":"chat.completion","created":1,
            "model":"MiniMax-M3","choices":[{"index":0,"message":{"role":"assistant","content":"ok"},
                                             "finish_reason":"stop"}]})
    monkeypatch.setattr(httpx.AsyncHTTPTransport,"handle_async_request",send)


async def ask(model):
    return await model(messages=[Msg(name="user",role="user",content=[TextBlock(text="fictional")])])


@pytest.mark.parametrize("factory", [loinc.minimax, runtime.minimax], ids=["loinc","shared"])
@pytest.mark.parametrize("status",[429,402,503])
def test_switch_and_stay(settings,monkeypatch,factory,status,caplog):
    slots,events=[],[]
    install_transport(monkeypatch,status,slots)
    async def run():
        model=factory()
        model.on_failover=events.append
        assert not model.client._client.follow_redirects and not model.client._client.trust_env
        try:
            await ask(model)
            await ask(model)
        finally:
            await model.client.close()
    asyncio.run(run())
    assert slots==[1,2,2]
    assert [(e["from_slot"],e["to_slot"]) for e in events]==[(1,2)]
    assert all(s not in caplog.text+str(events) for s in ("slot-a","slot-b"))


@pytest.mark.parametrize("status",[401,403,400,422,307,"all"])
def test_stop_on_credential_error_or_exhaustion(settings,monkeypatch,status):
    slots=[]
    install_transport(monkeypatch,status,slots)
    async def run():
        model=runtime.minimax()
        try:
            with pytest.raises(Exception) as exc:
                await ask(model)
            if status=="all":
                assert isinstance(exc.value, AllApiKeysRateLimitedError)
            else:
                assert exc.value.status_code==status
        finally:
            await model.client.close()
    asyncio.run(run())
    assert slots==([1,2] if status=="all" else [1])


def test_explicit_minimax_override_not_mixed(settings,monkeypatch):
    slots=[]
    install_transport(monkeypatch,429,slots)
    monkeypatch.setenv("MINIMAX_API_KEY","manual")
    with pytest.raises(SystemExit):
        runtime.minimax(project_only=True)
    async def run():
        model=loinc.minimax()
        try:
            await ask(model)
        finally:
            await model.client.close()
    asyncio.run(run())
    assert slots==[3]


def test_cli_restores_host_on_exception(monkeypatch):
    import logging
    import os

    log = logging.getLogger("as")
    monkeypatch.setattr(log, "disabled", False)
    previous = os.umask(0o027)
    try:
        with pytest.raises(SystemExit):
            with loinc.private_cli():
                assert log.disabled
                assert os.umask(0o077) == 0o077
                raise SystemExit(2)
        assert not log.disabled
        assert os.umask(0o027) == 0o027
    finally:
        os.umask(previous)
