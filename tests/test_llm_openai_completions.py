"""Golden roundtrip tests for the OpenAI Chat Completions adapter and the SSE reader.

Request direction: canonical history -> request payload snapshot.
Response direction: a recorded static SSE fixture -> canonical ModelResponse.
Both live in-repo so adding an OpenAI-compatible vendor is fixture+catalog work.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx
import pytest

from agent_code.llm.base import ModelRequestAborted, ModelStreamEvent
from agent_code.llm.protocols._sse import iter_sse_events
from agent_code.llm.protocols.openai_completions import OpenAICompletionsProvider
from agent_code.llm.types import assistant_message, make_text_block, user_message


class _Signal:
    def __init__(self) -> None:
        self._set = False

    def set(self) -> None:
        self._set = True

    def is_set(self) -> bool:
        return self._set


# ---- SSE reader ---------------------------------------------------------------


def _sse_response(chunks: list[bytes]) -> Any:
    """Build an httpx.Response yielding the given byte chunks sequentially."""

    async def stream() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    response = httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})
    response.request = httpx.Request("POST", "https://mock.local/v1/chat/completions")
    return response


@pytest.mark.asyncio
async def test_sse_parses_events_multi_line_data() -> None:
    chunks = [
        b'event: message\ndata: {"a": 1}\n\n',
        b"data: line1\ndata: line2\n\n",
        b": keepalive\n\n",
        b"data: [DONE]\n\n",
    ]
    events = [e async for e in iter_sse_events(_sse_response(chunks))]
    assert [e.event for e in events] == ["message", "", ""]
    assert [e.data for e in events] == ['{"a": 1}', "line1\nline2", "[DONE]"]


@pytest.mark.asyncio
async def test_sse_handles_crlf_and_split_chunks() -> None:
    chunks = [
        b"da",
        b"ta: {\"x\":\r\n",
        b"1}\r\n\r\n",
    ]
    events = [e async for e in iter_sse_events(_sse_response(chunks))]
    assert len(events) == 1
    assert events[0].json() == {"x": 1}


@pytest.mark.asyncio
async def test_sse_stops_on_signal() -> None:
    chunks = [b"data: a\n\n" * 100]
    signal = _Signal()
    signal.set()
    events = [e async for e in iter_sse_events(_sse_response(chunks), signal=signal)]
    assert events == []


# ---- Request direction (canonical -> payload) ---------------------------------

TOOL = type("Tool", (), {"name": "bash", "description": "Run a command", "parameters": {}})()


def test_usage_parser_ignores_malformed_fields() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    usage = provider._usage(
        {
            "prompt_tokens": "bad",
            "completion_tokens": 7,
            "prompt_tokens_details": "not-a-dict",
        }
    )
    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 7
    assert usage.cache_read_tokens == 0


def test_request_system_and_plain_text() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    payload = provider._build_request(
        [user_message("hello")],
        tools=None,
        system="be brief",
    )
    assert payload["messages"][0] == {"role": "system", "content": "be brief"}
    assert payload["messages"][1] == {"role": "user", "content": "hello"}
    assert payload["model"] == "gpt-test"
    assert payload["stream"] is True


def test_request_tool_use_becomes_tool_calls_array() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    messages = [
        user_message("run ls"),
        assistant_message(
            [
                {"type": "thinking", "thinking": "hidden", "signature": "sig"},
                make_text_block("running"),
                {
                    "type": "tool_use",
                    "id": "call_1",
                    "name": "bash",
                    "input": {"command": "ls"},
                },
            ]
        ),
        user_message(
            [{"type": "tool_result", "tool_use_id": "call_1", "content": "a.txt", "is_error": False}]
        ),
    ]
    payload = provider._build_request(messages, tools=[TOOL], system=None)
    msgs = payload["messages"]
    assistant = msgs[1]
    assert "thinking" not in json.dumps(assistant)
    assert assistant["tool_calls"][0]["function"]["name"] == "bash"
    assert json.loads(assistant["tool_calls"][0]["function"]["arguments"]) == {"command": "ls"}
    assert assistant["content"] == "running"
    assert msgs[2] == {"role": "tool", "tool_call_id": "call_1", "content": "a.txt"}
    assert payload["tools"][0]["function"]["name"] == "bash"


def test_request_tool_only_assistant_has_null_content() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    messages = [
        assistant_message(
            [{"type": "tool_use", "id": "t1", "name": "bash", "input": {}}]
        ),
    ]
    payload = provider._build_request(messages, tools=None, system=None)
    assert payload["messages"][0]["content"] is None
    assert payload["messages"][0]["tool_calls"][0]["id"] == "t1"


# ---- Response direction (SSE fixture -> canonical) -----------------------------


def _patch_send(fake: Any) -> None:
    """Swap ``httpx.AsyncClient.send`` for a canned responder (restored by the caller)."""
    setattr(httpx.AsyncClient, "send", fake)


def _chat_chunks(
    *,
    deltas: list[str],
    tool_deltas: list[dict[str, Any]] | None = None,
    finish: str = "stop",
    usage: dict[str, Any] | None = None,
) -> list[bytes]:
    """Encode a canned Chat Completions SSE stream."""
    out: list[bytes] = []
    for text in deltas:
        out.append(
            json.dumps({"choices": [{"delta": {"content": text}}]}).encode() + b"\n\n"
        )
    for tc in tool_deltas or []:
        out.append(json.dumps({"choices": [{"delta": {"tool_calls": [tc]}}]}).encode() + b"\n\n")
    out.append(
        json.dumps({"choices": [{"delta": {}, "finish_reason": finish}]}).encode() + b"\n\n"
    )
    if usage:
        out.append(json.dumps({"choices": [], "usage": usage}).encode() + b"\n\n")
    out.append(b"data: [DONE]\n\n")
    return out


async def _collect(
    provider: OpenAICompletionsProvider,
    messages: Sequence[Mapping[str, Any]],
) -> list[ModelStreamEvent]:
    events: list[ModelStreamEvent] = []
    async for event in provider.complete_stream(messages):
        events.append(event)
    return events


@pytest.mark.asyncio
async def test_stream_text_completion_golden() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")

    chunks = _chat_chunks(
        deltas=["Hel", "lo"],
        finish="stop",
        usage={"prompt_tokens": 12, "completion_tokens": 5},
    )

    captured: dict[str, Any] = {}

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        captured["payload"] = json.loads(request.content)
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = await _collect(provider, [user_message("hi")])
    finally:
        httpx.AsyncClient.send = original

    assert [e.text for e in events if e.type == "text_delta"] == ["Hel", "lo"]
    final = events[-1].response
    assert final is not None
    assert final.text == "Hello"
    assert final.stop_reason == "end_turn"
    assert final.usage is not None and final.usage.input_tokens == 12
    assert final.assistant_content == [{"type": "text", "text": "Hello"}]
    assert captured["payload"]["messages"][0]["content"] == "hi"


@pytest.mark.asyncio
async def test_stream_tool_call_aggregation_golden() -> None:
    """delta.tool_calls argument fragments must be reassembled by index before parse."""
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    chunks = _chat_chunks(
        deltas=[],
        tool_deltas=[
            {"index": 0, "id": "c1", "function": {"name": "bash", "arguments": '{"comm'}},
            {"index": 0, "function": {"arguments": 'and": "ls"}'}},
            {"index": 1, "id": "c2", "function": {"name": "read", "arguments": '{"p": 1}'}},
        ],
        finish="tool_calls",
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = await _collect(provider, [user_message("hi")])
    finally:
        httpx.AsyncClient.send = original

    final = events[-1].response
    assert final is not None
    assert final.stop_reason == "tool_use"
    assert final.tool_calls is not None
    by_id = {c.id: c for c in final.tool_calls}
    assert by_id["c1"].arguments == {"command": "ls"}
    assert by_id["c2"].arguments == {"p": 1}


@pytest.mark.asyncio
async def test_stream_stop_reason_length_maps_to_max_tokens() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    chunks = _chat_chunks(deltas=["partial"], finish="length")

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = await _collect(provider, [user_message("hi")])
    finally:
        httpx.AsyncClient.send = original

    final = events[-1].response
    assert final is not None and final.stop_reason == "max_tokens"


@pytest.mark.asyncio
async def test_stream_abort_raises() -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    signal = _Signal()

    async def slow_chunks() -> AsyncIterator[bytes]:
        yield json.dumps({"choices": [{"delta": {"content": "a"}}]}).encode() + b"\n\n"
        signal.set()
        yield b""

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        response = httpx.Response(
            200, content=slow_chunks(), headers={"content-type": "text/event-stream"}
        )
        response.request = request
        return response

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        with pytest.raises(ModelRequestAborted):
            async for _ in provider.complete_stream([user_message("hi")], signal=signal):
                pass
    finally:
        httpx.AsyncClient.send = original


# ---- malformed tool arguments and transient failures --------------------------


@pytest.mark.asyncio
async def test_stream_truncated_tool_arguments_report_the_raw_text() -> None:
    """Truncated argument JSON must not degrade into an empty argument object."""
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    chunks = _chat_chunks(
        deltas=[],
        tool_deltas=[
            {"index": 0, "id": "c1", "function": {"name": "read_file", "arguments": '{"path": "a'}},
        ],
        finish="tool_calls",
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = await _collect(provider, [user_message("hi")])
    finally:
        httpx.AsyncClient.send = original

    final = events[-1].response
    assert final is not None and final.tool_calls is not None
    call = final.tool_calls[0]
    assert call.arguments == {}
    assert call.arguments_error is not None
    assert '{"path": "a' in call.arguments_error


@pytest.mark.asyncio
async def test_stream_429_is_retried_before_any_output(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    chunks = _chat_chunks(deltas=["ok"], finish="stop")
    attempts = 0

    async def fake_sleep(delay: float, signal: Any = None) -> None:
        return None

    monkeypatch.setattr("agent_code.llm.protocols._retry.sleep_with_signal", fake_sleep)

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "0"}, request=request)
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = await _collect(provider, [user_message("hi")])
    finally:
        httpx.AsyncClient.send = original

    assert attempts == 2
    final = events[-1].response
    assert final is not None and final.text == "ok"


@pytest.mark.asyncio
async def test_stream_500_is_not_retried_once_it_is_final(monkeypatch: pytest.MonkeyPatch) -> None:
    provider = OpenAICompletionsProvider(model="gpt-test", api_key="k")
    attempts = 0

    async def fake_sleep(delay: float, signal: Any = None) -> None:
        return None

    monkeypatch.setattr("agent_code.llm.protocols._retry.sleep_with_signal", fake_sleep)

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500, request=request)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        with pytest.raises(httpx.HTTPStatusError):
            await _collect(provider, [user_message("hi")])
    finally:
        httpx.AsyncClient.send = original

    # One initial attempt plus the shared retry budget; no more.
    assert attempts == 3
