"""Exercise workbench model selection through the real OpenAI client, using synthetic keys."""
import asyncio
import json

import httpx
import pytest
from agentscope.message import Msg, TextBlock

from agent.runtime import M3_CONTEXT_SIZE, create_context_config, make_model
from lib import agent_runtime


@pytest.mark.parametrize("custom", [False, True])
def test_validation_model_route_and_key_rotation(monkeypatch, custom, caplog):
    configured = {
        "model": "MiniMax-M3", "base_url": "https://project.invalid/v1",
        "api_keys": ["project-first", "project-second"], "seed": 666, "temperature": 0.1,
    }
    monkeypatch.setattr(agent_runtime, "effective_agent_config", lambda _: configured)
    for name in ("OPENAI_API_KEYS_JSON", "OPENAI_API_KEY", "OPENAI_API_BASE", "MODEL_NAME",
                 "DCA_CUSTOM_MODEL", "AGENT_TEMPERATURE", "AGENT_SEED",
                 "AGENT_CONTEXT_WINDOW_TOKENS", "MODEL_CONTEXT_TOKENS"):
        monkeypatch.delenv(name, raising=False)

    if custom:
        monkeypatch.setenv("DCA_CUSTOM_MODEL", "1")
        monkeypatch.setenv("MODEL_NAME", "compatible/tool-model")
        monkeypatch.setenv("OPENAI_API_BASE", "https://provider.invalid/openai/v1")
        monkeypatch.setenv("OPENAI_API_KEYS_JSON", json.dumps(["custom-first", "custom-second"]))
    environment = agent_runtime.build_worker_model_environment("react_planner", "MiniMax-M3")
    assert environment.get("DCA_CUSTOM_MODEL") == ("1" if custom else None)
    assert ("AGENT_SEED" in environment) is (not custom)
    for key, value in environment.items():
        monkeypatch.setenv(key, value)
    expected_keys = ["custom-first", "custom-second"] if custom else configured["api_keys"]
    expected_base = "https://provider.invalid/openai/v1" if custom else configured["base_url"]
    expected_model = "compatible/tool-model" if custom else configured["model"]
    seen = []
    failovers = []

    def reply(request):
        assert str(request.url) == expected_base + "/chat/completions"
        payload = json.loads(request.content)
        assert payload["model"] == expected_model
        assert payload["stream"] and payload["tools"][0]["function"]["name"] == "inspect_table"
        assert "parallel_tool_calls" not in payload
        if custom:
            assert "temperature" not in payload and "seed" not in payload
        else:
            assert payload["temperature"] == 0.1 and payload["seed"] == 666
        auth = request.headers["authorization"]
        if not seen or auth != seen[-1]:
            seen.append(auth)
        if auth == "Bearer " + expected_keys[0]:
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "limit " + auth}})
        chunk = {"id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": expected_model,
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")

    async def mocked_send(self, request, *args, **kwargs):
        return await httpx.MockTransport(reply).handle_async_request(request)

    # Intercept the real HTTP transport before the SDK constructs its client.
    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", mocked_send)

    async def request():
        model = make_model()
        model.on_failover = failovers.append
        try:
            response = await model(
                messages=[Msg(name="user", role="user", content=[TextBlock(text="tables")])],
                tools=[{"type": "function", "function": {"name": "inspect_table", "description": "inspect",
                                                         "parameters": {"type": "object", "properties": {}}}}],
            )
            chunks = [chunk async for chunk in response]
            assert chunks[-1].is_last
            assert model.context_size == (128_000 if custom else M3_CONTEXT_SIZE)
            assert model.context_size * create_context_config().trigger_ratio == (102_400 if custom else 409_600)
        finally:
            await model.aclose()

    asyncio.run(request())
    assert seen == ["Bearer " + key for key in expected_keys]
    assert [(e["from_slot"], e["to_slot"]) for e in failovers] == [(1, 2)]
    assert all(key not in caplog.text + json.dumps(failovers) for key in expected_keys)


def test_structured_summary_rotates_keys_and_keeps_the_working_slot(monkeypatch):
    slots = []

    async def send(self, request):
        auth = request.headers["authorization"]
        if auth == "Bearer offline-1":
            slots.append(1)
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "limit"}})
        assert auth == "Bearer offline-2"
        slots.append(2)
        payload = json.loads(request.content)
        name = payload["tools"][0]["function"]["name"]
        assert name == "generate_structured_output"
        call = {"id": "tool-1", "type": "function",
                "function": {"name": name, "arguments": json.dumps({"summary": "ok"})}}
        message = {"role": "assistant", "content": None, "tool_calls": [call]}
        return httpx.Response(200, json={
            "id": "response-1", "created": 1, "model": "offline", "object": "chat.completion",
            "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls"}],
        })

    monkeypatch.setattr(httpx.AsyncHTTPTransport, "handle_async_request", send)

    async def exercise():
        model = agent_runtime.RotatingOpenAIChatModel(
            api_keys=["offline-1", "offline-2"], base_url="https://example.invalid/v1",
            model="offline", stream=False, context_size=128_000,
        )
        try:
            for _ in range(2):
                result = await model.generate_structured_output(
                    messages=[Msg(name="user", role="user", content=[TextBlock(text="summarize")])],
                    structured_model={"type": "object", "properties": {"summary": {"type": "string"}},
                                      "required": ["summary"]},
                )
                assert result.content == {"summary": "ok"}
        finally:
            await model.aclose()

    asyncio.run(exercise())
    # The provider SDK may retry the rate-limited request before our failover.
    assert slots[0] == 1 and slots[-2:] == [2, 2] and slots.count(2) == 2
