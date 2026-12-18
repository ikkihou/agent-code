"""Golden roundtrip tests for the OpenAI Responses adapter (stateless mode)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from agent_code.llm.protocols.openai_responses import OpenAIResponsesProvider
from agent_code.llm.types import assistant_message, user_message


def _sse_response(chunks: list[bytes]) -> Any:
    """Build an httpx.Response yielding the given byte chunks sequentially."""

    async def stream() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    response = httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})
    response.request = httpx.Request("POST", "https://mock.local/v1/responses")
    return response


def _patch_send(fake: Any) -> None:
    """Swap ``httpx.AsyncClient.send`` for a canned responder (restored by the caller)."""
    setattr(httpx.AsyncClient, "send", fake)


def _resp_chunks(events: list[dict[str, Any]]) -> list[bytes]:
    """Encode canned Responses SSE semantic events."""
    return [json.dumps(e).encode() + b"\n\n" for e in events]


def test_usage_parser_ignores_malformed_fields() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    usage = provider._usage(
        {
            "input_tokens": [],
            "output_tokens": "bad",
            "input_tokens_details": [],
        }
    )
    assert usage is None


def test_request_stateless_replay_and_reasoning_signature() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    messages = [
        user_message("hi"),
        assistant_message(
            [
                {"type": "thinking", "thinking": "", "signature": "ENC"},
            ]
        ),
    ]
    payload = provider._build_request(messages, tools=None, system="sys")
    assert payload["store"] is False
    assert "previous_response_id" not in payload
    items = payload["input"]
    assert items[0] == {"role": "system", "content": "sys"}
    assert any(i.get("type") == "reasoning" for i in items)
    reasoning = next(i for i in items if i.get("type") == "reasoning")
    assert reasoning["encrypted_content"] == "ENC"
    assert items[1] == {"type": "message", "role": "user", "content": "hi"}


def test_request_tool_result_becomes_function_call_output() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    messages = [
        assistant_message(
            [
                {"type": "tool_use", "id": "c1", "name": "bash", "input": {"c": "ls"}},
            ]
        ),
        user_message(
            [{"type": "tool_result", "tool_use_id": "c1", "content": "out", "is_error": False}]
        ),
    ]
    payload = provider._build_request(messages, tools=None, system=None)
    types = [i["type"] for i in payload["input"]]
    assert types == ["function_call", "function_call_output"]
    assert payload["input"][0]["call_id"] == "c1"
    assert json.loads(payload["input"][0]["arguments"]) == {"c": "ls"}
    assert payload["input"][1]["output"] == "out"


@pytest.mark.asyncio
async def test_stream_function_call_golden() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    chunks = _resp_chunks(
        [
            {"type": "response.output_item.added",
             "item": {"type": "function_call", "call_id": "c9", "name": "bash"},
             "output_index": 0},
            {"type": "response.function_call_arguments.delta", "delta": '{"comm', "output_index": 0},
            {"type": "response.function_call_arguments.delta", "delta": 'and": "ls"}', "output_index": 0},
            {"type": "response.output_item.done",
             "item": {"type": "function_call", "call_id": "c9", "name": "bash"},
             "output_index": 0},
            {"type": "response.completed",
             "response": {"status": "completed",
                          "usage": {"input_tokens": 10, "output_tokens": 3}}},
        ]
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("hi")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None
    assert final.stop_reason == "end_turn"
    assert final.tool_calls is not None
    assert final.tool_calls[0].id == "c9"
    assert final.tool_calls[0].name == "bash"
    assert final.tool_calls[0].arguments == {"command": "ls"}
    assert final.usage is not None and final.usage.input_tokens == 10


@pytest.mark.asyncio
async def test_stream_reasoning_signature_roundtrip() -> None:
    """encrypted_content must land in the canonical thinking block's signature slot."""
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    chunks = _resp_chunks(
        [
            {"type": "response.output_item.added",
             "item": {"type": "reasoning", "encrypted_content": "XYZ"},
             "output_index": 0},
            {"type": "response.output_text.delta", "delta": "answer", "output_index": 1},
            {"type": "response.completed", "response": {"status": "completed"}},
        ]
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("hi")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None
    thinking = [b for b in final.assistant_content or [] if b["type"] == "thinking"]
    assert len(thinking) == 1
    assert thinking[0]["signature"] == "XYZ"
    assert final.text == "answer"


@pytest.mark.asyncio
async def test_stream_incomplete_maps_to_max_tokens() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    chunks = _resp_chunks(
        [
            {"type": "response.output_text.delta", "delta": "cut", "output_index": 0},
            {"type": "response.completed",
             "response": {"status": "incomplete",
                          "incomplete_details": {"reason": "max_output_tokens"}}},
        ]
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("hi")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None and final.stop_reason == "max_tokens"


@pytest.mark.asyncio
async def test_stream_text_roundtrip() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    chunks = _resp_chunks(
        [
            {"type": "response.output_text.delta", "delta": "He", "output_index": 0},
            {"type": "response.output_text.delta", "delta": "y", "output_index": 0},
            {"type": "response.completed", "response": {"status": "completed"}},
        ]
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("hi")])]
    finally:
        _patch_send(original)

    deltas = [e.text for e in events if e.type == "text_delta"]
    assert deltas == ["He", "y"]
    final = events[-1].response
    assert final is not None
    assert final.text == "Hey"
    assert final.assistant_content == [{"type": "text", "text": "Hey"}]



@pytest.mark.asyncio
async def test_stream_truncated_tool_arguments_report_the_raw_text() -> None:
    provider = OpenAIResponsesProvider(model="gpt-test", api_key="k")
    chunks = _resp_chunks(
        [
            {"type": "response.output_item.added",
             "item": {"type": "function_call", "call_id": "c9", "name": "read_file"},
             "output_index": 0},
            {"type": "response.function_call_arguments.delta", "delta": '{"path": "a', "output_index": 0},
            {"type": "response.output_item.done",
             "item": {"type": "function_call", "call_id": "c9", "name": "read_file"},
             "output_index": 0},
            {"type": "response.completed", "response": {"status": "completed"}},
        ]
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("hi")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None and final.tool_calls is not None
    call = final.tool_calls[0]
    assert call.arguments == {}
    assert call.arguments_error is not None
    assert '{"path": "a' in call.arguments_error
