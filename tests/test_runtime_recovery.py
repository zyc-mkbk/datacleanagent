import asyncio
import io
import json
import logging

import httpx
import pytest
from agentscope.agent import Agent, ContextConfig
from agentscope.credential import OpenAICredential
from agentscope.event import (
    ModelCallEndEvent, ModelCallStartEvent, TextBlockDeltaEvent, ToolResultEndEvent,
)
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatResponse, FinishedReason
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState

from agent import runtime
from agent.runtime import ReasoningRetryMiddleware
from lib.agent_runtime import ManagedOpenAIChatModel


def _is_summary(kwargs):
    return any(t["function"]["name"] == "generate_structured_output" for t in kwargs.get("tools") or [])


def _model():
    return ManagedOpenAIChatModel(
        credential=OpenAICredential(api_key="offline", base_url="https://example.invalid/v1"),
        model="offline", context_size=runtime.M3_CONTEXT_SIZE, formatter=OpenAIChatFormatter(),
        stream=False, max_retries=0,
    )


@pytest.fixture
def agent(tmp_path):
    model = _model()
    yield Agent(
        name="test", system_prompt="test", model=model, toolkit=runtime.build_toolkit(tmp_path),
        state=AgentState(permission_context=PermissionContext(mode=PermissionMode.BYPASS)),
        middlewares=[ReasoningRetryMiddleware(base_delay=0)],
        context_config=runtime.create_context_config(),
    )
    asyncio.run(model.aclose())


@pytest.mark.parametrize("tokens,mode", [
    (409_599, "below"),
    (409_600, "valid"),
    (496_434, "recover"),
    (496_434, "missing"),
    (496_434, "wrong_type"),
    (None, "first_failure"),
])
def test_native_compression_continues(tmp_path, monkeypatch, tokens, mode):
    """Exercise the production runtime, native schema and real offloader without an API."""
    model = _model()
    monkeypatch.setattr(runtime, "make_model", lambda: model)
    for key in runtime.MODEL_SECRET_ENV_KEYS:
        monkeypatch.delenv(key, raising=False)
    worker = runtime.DataCleanAgentRuntime(runtime.DataCleanAgentConfig(tmp_path), output=io.StringIO())
    config = ContextConfig()
    fields = config.summary_schema["required"]
    attempts = []
    requests = []
    marker = "synthetic-rejected-field"
    valid = dict.fromkeys(fields, "verified summary")
    previous = "" if mode == "first_failure" else "previous summary"
    old = "older development history"
    if tokens is None:
        old += "x" * 1_740_000  # let the SDK count a real, long input
    recent = "recent validation feedback"

    async def token_count(messages, tools):
        # Keep the most recent request, compress old history as one block.
        return tokens if any(old in m.get_text_content() for m in messages) else 100

    async def fake_api(model_name, *, messages, **kwargs):
        text = "\n".join(m.get_text_content() for m in messages)
        if _is_summary(kwargs):
            assert kwargs["tools"][0]["function"]["parameters"] == config.summary_schema
            assert old in text and previous in text
            attempts.append(kwargs.get("tool_choice"))
            payload = valid.copy()
            if mode in {"missing", "first_failure"} or (mode == "recover" and len(attempts) == 1):
                payload.pop("next_steps")
                payload["current_state"] = marker
            elif mode == "wrong_type":
                payload["current_state"] = {"invalid": marker}
            return ChatResponse(content=[ToolCallBlock(
                id="summary", name="generate_structured_output", input=json.dumps(payload),
            )], is_last=True)
        requests.append(text)
        return ChatResponse(content=[TextBlock(text="continued")], is_last=True)

    if tokens is not None:
        monkeypatch.setattr(model, "count_tokens", token_count)
    monkeypatch.setattr(model, "_call_api", fake_api)
    native_logs = io.StringIO()
    handler = logging.StreamHandler(native_logs)
    log = logging.getLogger("as")

    async def exercise():
        await worker.initialize()
        try:
            assert type(worker.agent) is Agent
            assert worker.agent.context_config == ContextConfig(tool_result_limit=4_000)
            worker.agent.state.summary = previous
            await worker.agent.observe(UserMsg(name="user", content=old))
            result = await worker.run_turn(recent)
            assert result.status == "SUCCESS" and result.text == "continued"
            assert result.compactions == int(mode != "below")
        finally:
            await worker.close()

    log.addHandler(handler)
    try:
        asyncio.run(exercise())
    finally:
        log.removeHandler(handler)
    assert len(requests) == 1 and recent in requests[0] and marker not in requests[0]
    audit = (worker.run_dir / "tool_audit.jsonl").read_text()
    events = [json.loads(line)["event"] for line in audit.splitlines()]
    assert marker not in native_logs.getvalue() + audit + worker.output.getvalue()
    for file in ["run_manifest.json", "run_report.json"]:
        spec = json.loads((worker.run_dir / file).read_text())["compression"]
        assert spec["trigger_tokens"] == 409_600 and spec["keep_recent_tokens"] == 51_200
        assert spec["fallback_to_truncation"] is True
    if mode == "below":
        assert not attempts and old in requests[0] and not events
        return
    assert "compression_start" in events and "compression_end" in events
    assert old not in requests[0]
    saved = list((worker.run_dir / "workspace").rglob("context.jsonl"))
    assert len(saved) == 1 and old in saved[0].read_text()
    if mode in {"missing", "wrong_type", "first_failure"}:
        assert len(attempts) > 1 and previous in requests[0]
        assert "verified summary" not in requests[0]
        assert "Falling back to context truncation" in native_logs.getvalue()
        if not previous:
            assert "truncated" in requests[0] and "context.jsonl" in requests[0]
    else:
        assert len(attempts) == (2 if mode == "recover" else 1)
        assert "verified summary" in requests[0]


def test_provider_overflow_uses_native_compression_once(agent, monkeypatch):
    attempts = []
    cfg = agent.context_config.model_copy(deep=True)

    async def fake_api(model_name, *, messages, **kwargs):
        if _is_summary(kwargs):
            attempts.append("compression")
            payload = dict.fromkeys(cfg.summary_schema["required"], "short summary")
            return ChatResponse(content=[ToolCallBlock(
                id="summary", name="generate_structured_output", input=json.dumps(payload),
            )], is_last=True)
        attempts.append("request")
        if len(attempts) == 1:
            raise ValueError("context_length_exceeded")
        assert any("short summary" in m.get_text_content() for m in messages)
        return ChatResponse(content=[TextBlock(text="recovered")], is_last=True)

    monkeypatch.setattr(agent.model, "_call_api", fake_api)
    reply = asyncio.run(agent.reply(UserMsg(name="user", content="synthetic task" * 25000)))
    assert reply.get_text_content() == "recovered"
    assert attempts == ["request", "compression", "request"]
    assert agent.context_config == cfg


@pytest.mark.parametrize("error_type", [httpx.ReadError, httpx.ReadTimeout])
def test_partial_stream_retries_inside_turn_and_executes_one_tool(agent, tmp_path, monkeypatch, error_type):
    attempts = 0

    async def fake_call(model_name, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 3:
            return ChatResponse(content=[TextBlock(text="complete")], is_last=True)
        name = "discarded" if attempts == 1 else "accepted"
        tool = ToolCallBlock(id=name, name="Write", input=json.dumps({
            "file_path": str(tmp_path / name), "content": "synthetic result",
        }))

        async def stream():
            if attempts == 1:
                yield ChatResponse(content=[TextBlock(text="discard this prefix")], is_last=False)
            yield ChatResponse(content=[tool], is_last=False)
            if attempts == 1:
                raise error_type("synthetic disconnect")
            yield ChatResponse(content=[tool], is_last=True)
        return stream()

    monkeypatch.setattr(agent.model, "_call_api", fake_call)

    async def exercise():
        return [e async for e in agent.reply_stream(UserMsg(name="user", content="write once"))]

    events = asyncio.run(exercise())
    assert attempts == 3
    assert not (tmp_path / "discarded").exists()
    assert (tmp_path / "accepted").read_text() == "synthetic result"
    assert [e.tool_call_id for e in events if isinstance(e, ToolResultEndEvent)] == ["accepted"]
    assert [e.delta for e in events if isinstance(e, TextBlockDeltaEvent)] == ["complete"]
    assert "discard this prefix" not in str(agent.state.context)


@pytest.mark.parametrize("second_interrupted", [False, True])
def test_interrupted_tool_is_never_saved_or_executed(agent, tmp_path, monkeypatch, second_interrupted):
    attempts = 0

    async def fake_call(model_name, **kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 2 and not second_interrupted:
            return ChatResponse(content=[TextBlock(text="recovered")], is_last=True)
        return ChatResponse(
            content=[ToolCallBlock(
                id="aborted", name="Write",
                input=json.dumps({"file_path": str(tmp_path / "aborted"), "content": "bad"}),
            )],
            is_last=True, finished_reason=FinishedReason.INTERRUPTED,
        )

    monkeypatch.setattr(agent.model, "_call_api", fake_call)

    async def exercise():
        task = UserMsg(name="user", content="synthetic task")
        if second_interrupted:
            with pytest.raises(RuntimeError, match="interrupted tool call"):
                await agent.reply(task)
        else:
            assert (await agent.reply(task)).get_text_content() == "recovered"

    asyncio.run(exercise())
    assert attempts == 2
    assert not (tmp_path / "aborted").exists()
    assert not any(msg.get_content_blocks("tool_call") for msg in agent.state.context)


def test_user_cancel_during_model_stream_cannot_retry_tool(agent, tmp_path, monkeypatch):
    attempts = 0

    async def fake_call(model_name, **kwargs):
        nonlocal attempts
        attempts += 1

        async def stream():
            yield ChatResponse(content=[ToolCallBlock(
                id="cancelled", name="Write",
                input=json.dumps({"file_path": str(tmp_path / "cancelled"), "content": "bad"}),
            )], is_last=False)
            asyncio.current_task().cancel()
            await asyncio.sleep(0)
        return stream()

    monkeypatch.setattr(agent.model, "_call_api", fake_call)
    agent.react_config.interruption_raise_cancelled_error = True

    async def exercise():
        with pytest.raises(asyncio.CancelledError):
            await asyncio.create_task(agent.reply(UserMsg(name="user", content="synthetic task")))

    asyncio.run(exercise())
    assert attempts == 1
    assert not (tmp_path / "cancelled").exists()


@pytest.mark.parametrize("error,after_end,expected_calls", [
    (httpx.ReadError("offline"), False, 3),
    (httpx.ReadError("offline"), True, 1),
    (asyncio.CancelledError(), False, 1),
    (ValueError("non-transient error"), False, 1),
])
def test_retries_are_bounded_and_only_before_commit(error, after_end, expected_calls):
    attempts = 0
    events = []

    async def stream():
        nonlocal attempts
        attempts += 1
        yield ModelCallStartEvent(reply_id="r", model_name="offline")
        yield TextBlockDeltaEvent(reply_id="r", block_id="b", delta="prefix")
        if after_end:
            yield ModelCallEndEvent(reply_id="r", input_tokens=1, output_tokens=1)
        raise error

    async def exercise():
        middleware = ReasoningRetryMiddleware(base_delay=0)
        with pytest.raises(type(error)):
            async for event in middleware.on_reasoning(None, {}, stream):
                events.append(event)

    asyncio.run(exercise())
    assert attempts == expected_calls
    assert sum(isinstance(e, ModelCallStartEvent) for e in events) == 1
    assert sum(isinstance(e, TextBlockDeltaEvent) for e in events) == int(after_end)
