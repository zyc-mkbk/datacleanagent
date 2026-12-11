import asyncio
import json

import httpx
import pytest
from agentscope.credential import OpenAICredential
from agentscope.event import (
    ModelCallEndEvent, ModelCallStartEvent, TextBlockDeltaEvent, ToolResultEndEvent,
)
from agentscope.formatter import OpenAIChatFormatter
from agentscope.message import TextBlock, ToolCallBlock, UserMsg
from agentscope.model import ChatResponse, FinishedReason, OpenAIChatModel
from agentscope.permission import PermissionContext, PermissionMode
from agentscope.state import AgentState

from agent.runtime import (
    CompactionAgent, CompressionPolicy, CompressionSummary,
    ReasoningRetryMiddleware, build_toolkit, create_context_config,
)


@pytest.fixture
def agent(tmp_path):
    policy = CompressionPolicy()
    model = OpenAIChatModel(
        credential=OpenAICredential(api_key="offline", base_url="https://example.invalid/v1"),
        model="offline", context_size=policy.context_size, formatter=OpenAIChatFormatter(), stream=False,
    )
    return CompactionAgent(
        name="test", system_prompt="test", model=model, toolkit=build_toolkit(tmp_path),
        state=AgentState(permission_context=PermissionContext(mode=PermissionMode.BYPASS)),
        middlewares=[ReasoningRetryMiddleware(base_delay=0)],
        compression_policy=policy, context_config=create_context_config(policy),
    )


@pytest.mark.parametrize("invalid", ["missing_field", "object_in_string"])
@pytest.mark.parametrize("recovers", [True, False])
def test_summary_uses_original_context_until_schema_valid(agent, monkeypatch, invalid, recovers):
    valid = dict.fromkeys(CompressionSummary.model_fields, "verified summary")
    prompts = []
    events = []
    agent.on_compaction = events.append
    original = "synthetic task evidence"

    async def token_count(*args, **kwargs):
        return agent.compression_policy.trigger_tokens

    async def fake_api(model_name, *, messages, **kwargs):
        if "verified summary" in agent.state.summary:
            assert any("verified summary" in msg.get_text_content() for msg in messages)
            return ChatResponse(content=[TextBlock(text="continued current turn")], is_last=True)
        assert any(original in msg.get_text_content() for msg in messages)
        assert agent.state.summary == "previous summary"
        prompts.append(messages[-1].get_text_content())
        payload = valid.copy()
        if len(prompts) == 1 or not recovers:
            if invalid == "missing_field":
                del payload["files_created_or_modified"]
            else:
                payload["files_read"] = {"private-test-value": 1}
        return ChatResponse(content=[ToolCallBlock(
            id="summary", name="generate_structured_output", input=json.dumps(payload),
        )], is_last=True)

    monkeypatch.setattr(agent.model, "count_tokens", token_count)
    monkeypatch.setattr(agent.model, "_call_api", fake_api)
    agent.state.summary = "previous summary"
    task = UserMsg(name="user", content=original)

    async def exercise():
        if recovers:
            reply = await agent.reply(task)
            assert reply.get_text_content() == "continued current turn"
            assert "verified summary" in agent.state.summary
        else:
            with pytest.raises(RuntimeError, match="summary"):
                await agent.reply(task)
            assert agent.state.summary == "previous summary"
            assert agent.state.context == [task]

    asyncio.run(exercise())
    assert len(prompts) == (2 if recovers else 3)
    assert agent.context_config.compression_prompt in prompts[0]
    assert prompts[0] != prompts[1]
    field = "files_created_or_modified" if invalid == "missing_field" else "files_read"
    assert events[1]["fields"] == [field]
    assert "private-test-value" not in prompts[1] + json.dumps(events)
    kinds = [event["event"] for event in events]
    assert kinds == (["compression_start", "compression_retry", "compression_end"] if recovers
                     else ["compression_start", "compression_retry", "compression_retry"])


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
