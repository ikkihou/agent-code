"""Golden roundtrip tests for the Google Gemini generateContent adapter."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from agent_code.llm.protocols.google_genai import GoogleGenAIProvider
from agent_code.llm.types import assistant_message, user_message


def _sse_response(chunks: list[bytes]) -> Any:
    async def stream() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield chunk

    response = httpx.Response(200, content=stream(), headers={"content-type": "text/event-stream"})
    response.request = httpx.Request("POST", "https://mock.local/v1beta/models")
    return response


def _patch_send(fake: Any) -> None:
    setattr(httpx.AsyncClient, "send", fake)


def test_usage_parser_ignores_malformed_fields() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    usage = provider._usage(
        {
            "promptTokenCount": "bad",
            "thoughtsTokenCount": None,
            "candidatesTokenCount": 7,
        }
    )
    assert usage is not None
    assert usage.input_tokens == 0
    assert usage.output_tokens == 7


def test_request_system_instruction_and_role_mapping() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    payload = provider._build_request(
        [user_message("hi"), assistant_message([{"type": "text", "text": "hello"}])],
        tools=None,
        system="be brief",
    )
    assert payload["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert payload["contents"][0] == {"role": "user", "parts": [{"text": "hi"}]}
    assert payload["contents"][1]["role"] == "model"


def test_request_function_call_and_response_pairing() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    messages = [
        user_message("run"),
        assistant_message(
            [
                {"type": "tool_use", "id": "c1", "name": "bash", "input": {"command": "ls"}},
            ]
        ),
        user_message(
            [{"type": "tool_result", "tool_use_id": "c1", "content": "out", "is_error": False}]
        ),
    ]
    payload = provider._build_request(messages, tools=None, system=None)
    model_parts = payload["contents"][1]["parts"]
    assert model_parts[0]["functionCall"]["name"] == "bash"
    assert model_parts[0]["functionCall"]["args"] == {"command": "ls"}
    user_parts = payload["contents"][2]["parts"]
    assert user_parts[0]["functionResponse"]["name"] == "bash"
    assert user_parts[0]["functionResponse"]["response"]["result"] == "out"


def test_request_thinking_signature_roundtrip() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    messages = [
        assistant_message(
            [
                {"type": "thinking", "thinking": "hmm", "signature": "TSIG"},
                {"type": "text", "text": "done"},
            ]
        ),
    ]
    payload = provider._build_request(messages, tools=None, system=None)
    parts = payload["contents"][0]["parts"]
    assert parts[0]["thoughtSignature"] == "TSIG"
    assert parts[1]["text"] == "done"


def _gem_chunks(
    *,
    parts_batches: list[list[dict[str, Any]]],
    finish: str | None = "STOP",
    usage: dict[str, Any] | None = None,
) -> list[bytes]:
    out: list[bytes] = []
    for parts in parts_batches:
        candidate: dict[str, Any] = {"content": {"parts": parts}}
        if finish:
            candidate["finishReason"] = finish
        event: dict[str, Any] = {"candidates": [candidate]}
        if usage:
            event["usageMetadata"] = usage
        out.append(json.dumps(event).encode() + b"\n\n")
    return out


@pytest.mark.asyncio
async def test_stream_text_and_usage_golden() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    chunks = _gem_chunks(
        parts_batches=[[{"text": "He"}, {"text": "y"}]],
        finish="STOP",
        usage={"promptTokenCount": 9, "candidatesTokenCount": 2},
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
    assert final.stop_reason == "end_turn"
    assert final.usage is not None and final.usage.input_tokens == 9


@pytest.mark.asyncio
async def test_stream_thinking_parts_stay_out_of_text() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    chunks = _gem_chunks(
        parts_batches=[
            [{"text": "reasoning...", "thought": True, "thoughtSignature": "TS"}],
            [{"text": "answer"}],
        ],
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
    assert final.text == "answer"
    thinking = [b for b in final.assistant_content or [] if b["type"] == "thinking"]
    assert len(thinking) == 1
    assert thinking[0]["thinking"] == "reasoning..."
    assert thinking[0]["signature"] == "TS"


@pytest.mark.asyncio
async def test_stream_function_call_golden() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    chunks = _gem_chunks(
        parts_batches=[
            [
                {"text": "calling"},
                {"functionCall": {"name": "bash", "args": {"command": "ls"}}},
            ],
        ],
        finish="STOP",
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("run")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None
    assert final.text == "calling"
    assert final.tool_calls is not None
    assert final.tool_calls[0].name == "bash"
    assert final.tool_calls[0].arguments == {"command": "ls"}
    assert final.tool_calls[0].id  # synthetic id assigned


@pytest.mark.asyncio
async def test_stream_max_tokens_maps() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    chunks = _gem_chunks(parts_batches=[[{"text": "cut"}]], finish="MAX_TOKENS")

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
async def test_stream_non_object_tool_arguments_are_reported() -> None:
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    chunks = _gem_chunks(
        parts_batches=[[{"functionCall": {"name": "bash", "args": ["ls"]}}]],
        finish="STOP",
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("run")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None and final.tool_calls is not None
    call = final.tool_calls[0]
    assert call.arguments == {}
    assert call.arguments_error is not None
    assert "expected a JSON object, got array" in call.arguments_error


@pytest.mark.asyncio
async def test_stream_no_argument_call_stays_valid() -> None:
    """A functionCall without ``args`` is a no-argument call, not a malformed one."""
    provider = GoogleGenAIProvider(model="gemini-test", api_key="k")
    chunks = _gem_chunks(
        parts_batches=[[{"functionCall": {"name": "cron_list"}}]],
        finish="STOP",
    )

    async def fake_send(self: Any, request: httpx.Request, **kw: Any) -> Any:
        return _sse_response(chunks)

    original = httpx.AsyncClient.send
    _patch_send(fake_send)
    try:
        events = [e async for e in provider.complete_stream([user_message("run")])]
    finally:
        _patch_send(original)

    final = events[-1].response
    assert final is not None and final.tool_calls is not None
    assert final.tool_calls[0].arguments == {}
    assert final.tool_calls[0].arguments_error is None
