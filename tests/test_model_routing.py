"""Exercise workbench model selection through the real OpenAI client, using synthetic keys."""
import asyncio
import json

import httpx
import pytest
from agentscope.message import Msg, TextBlock

from agent.runtime import M3_CONTEXT_SIZE, CompressionPolicy, make_model
from lib import agent_runtime


@pytest.mark.parametrize("custom", [False, True])
def test_validation_model_route_and_key_rotation(monkeypatch, custom):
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
            return httpx.Response(429, headers={"retry-after-ms": "1"}, json={"error": {"message": "limit"}})
        chunk = {"id": "chat-1", "object": "chat.completion.chunk", "created": 1, "model": expected_model,
                 "choices": [{"index": 0, "delta": {"role": "assistant", "content": "ok"}, "finish_reason": "stop"}]}
        return httpx.Response(200, headers={"content-type": "text/event-stream"},
                              content="data: " + json.dumps(chunk) + "\n\ndata: [DONE]\n\n")

    async def request():
        model = make_model()
        async with httpx.AsyncClient(transport=httpx.MockTransport(reply)) as transport:
            model.client_kwargs["http_client"] = transport
            try:
                response = await model(
                    messages=[Msg(name="user", role="user", content=[TextBlock(text="tables")])],
                    tools=[{"type": "function", "function": {"name": "inspect_table", "description": "inspect",
                                                             "parameters": {"type": "object", "properties": {}}}}],
                )
                chunks = [chunk async for chunk in response]
                assert chunks[-1].is_last
                assert model.context_size == (128_000 if custom else M3_CONTEXT_SIZE)
                assert CompressionPolicy.for_context(model.context_size).trigger_tokens < model.context_size
            finally:
                await model.aclose()

    asyncio.run(request())
    assert seen == ["Bearer " + key for key in expected_keys]
