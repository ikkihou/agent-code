"""Contract tests for ``AnthropicProvider`` against the *real* AsyncAnthropic SDK.

An httpx MockTransport serves canned SSE, so these run offline while exercising the
actual SDK stream object. Hand-rolled fakes hid a real bug: the async SDK's
``get_final_message`` is a coroutine, unlike the sync SDK's property-style access, so a
fake with a synchronous method passed whether or not the provider awaited it.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from anthropic import AsyncAnthropic

from agent_code.llm import AnthropicProvider

Message = dict[str, Any]


def _sse(events: list[tuple[str, Message]]) -> str:
    return "".join(f"event: {name}\ndata: {json.dumps(data)}\n\n" for name, data in events)


def _message_start(message_id: str) -> tuple[str, Message]:
    return (
        "message_start",
        {
            "type": "message_start",
            "message": {
                "id": message_id,
                "type": "message",
                "role": "assistant",
                "model": "m",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 10, "output_tokens": 0},
            },
        },
    )


def _message_stop(stop_reason: str = "end_turn") -> list[tuple[str, Message]]:
    return [
        (
            "message_delta",
            {
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": None},
                "usage": {"output_tokens": 3},
            },
        ),
        ("message_stop", {"type": "message_stop"}),
    ]


def _text_stream(*parts: str) -> str:
    events: list[tuple[str, Message]] = [
        _message_start("m1"),
        (
            "content_block_start",
            {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        ),
        *[
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "text_delta", "text": part},
                },
            )
            for part in parts
        ],
        ("content_block_stop", {"type": "content_block_stop", "index": 0}),
        *_message_stop(),
    ]
    return _sse(events)


class _SlowByteStream(httpx.AsyncByteStream):
    """Deliver SSE bytes with a pause per line, so inter-event gaps exceed the poll."""

    def __init__(self, body: str, delay: float) -> None:
        self.body = body
        self.delay = delay

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for line in self.body.splitlines(keepends=True):
            await asyncio.sleep(self.delay)
            yield line.encode()


def _provider(handler: Any) -> AnthropicProvider:
    provider = object.__new__(AnthropicProvider)
    provider.model = "m"
    provider.max_tokens = 64
    provider.thinking_budget = None
    provider.base_url = "http://test"
    provider.client = AsyncAnthropic(
        api_key="sk-test",
        base_url="http://test",
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
        max_retries=0,
    )
    return provider


def _handler(body: str) -> Any:
    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, text=body
        )

    return handle


async def _collect(provider: AnthropicProvider) -> list[Any]:
    return [event async for event in provider.complete_stream([{"role": "user", "content": "hi"}])]


async def test_text_response_completes() -> None:
    """Regression: the final message must be awaited, or completing a turn raises."""
    provider = _provider(_handler(_text_stream("Hello", " world")))

    events = await _collect(provider)

    assert [e.text for e in events if e.type == "text_delta"] == ["Hello", " world"]
    completed = [e for e in events if e.type == "completed"]
    assert len(completed) == 1
    assert completed[0].response is not None
    assert completed[0].response.text == "Hello world"
    assert completed[0].response.stop_reason == "end_turn"


async def test_thinking_block_is_streamed_and_preserved() -> None:
    body = _sse(
        [
            _message_start("m1"),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "thinking", "thinking": "", "signature": ""},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "thinking_delta", "thinking": "pondering..."},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "signature_delta", "signature": "sig123"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            (
                "content_block_start",
                {"type": "content_block_start", "index": 1, "content_block": {"type": "text", "text": ""}},
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 1,
                    "delta": {"type": "text_delta", "text": "answer"},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 1}),
            *_message_stop(),
        ]
    )
    provider = _provider(_handler(body))

    events = await _collect(provider)

    assert [e.text for e in events if e.type == "thinking_delta"] == ["pondering..."]
    completed = [e for e in events if e.type == "completed"][0]
    assert completed.response is not None
    block_types = [block["type"] for block in completed.response.assistant_content]
    assert block_types == ["thinking", "text"]


async def test_tool_use_response_is_parsed() -> None:
    body = _sse(
        [
            _message_start("m1"),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {
                        "type": "tool_use",
                        "id": "toolu_1",
                        "name": "glob",
                        "input": {},
                    },
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"pattern": "*.py"}'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            *_message_stop("tool_use"),
        ]
    )
    provider = _provider(_handler(body))

    events = await _collect(provider)

    completed = [e for e in events if e.type == "completed"][0]
    assert completed.response is not None
    assert completed.response.stop_reason == "tool_use"
    assert completed.response.tool_calls is not None
    call = completed.response.tool_calls[0]
    assert (call.id, call.name, call.arguments) == ("toolu_1", "glob", {"pattern": "*.py"})


async def test_slow_stream_is_not_truncated_by_the_abort_poll() -> None:
    """Regression: the abort poll must not cancel a pending read on the SDK's async
    generator. Cancelling it closes the generator, so a reply whose tokens arrive slower
    than the poll interval was silently cut off mid-sentence."""

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            stream=_SlowByteStream(_text_stream("Hello ", "there ", "this ", "is ", "long."), 0.07),
        )

    provider = _provider(handle)

    events = await _collect(provider)

    text = "".join(e.text for e in events if e.type == "text_delta")
    assert text == "Hello there this is long."
    completed = [e for e in events if e.type == "completed"]
    assert completed and completed[0].response is not None
    assert completed[0].response.text == "Hello there this is long."


async def test_stream_error_is_raised() -> None:
    """A non-2xx response surfaces as an exception, not a silent empty completion."""

    def handle(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": {"message": "boom"}})

    provider = _provider(handle)

    with pytest.raises(Exception):
        await _collect(provider)


async def test_truncated_tool_arguments_report_the_raw_text() -> None:
    """The SDK decodes partial JSON leniently, so truncated input arrives as ``{}``.

    Without the adapter tracking the raw argument text, that looks exactly like a
    call that forgot its arguments.
    """
    body = _sse(
        [
            _message_start("m1"),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "glob", "input": {}},
                },
            ),
            (
                "content_block_delta",
                {
                    "type": "content_block_delta",
                    "index": 0,
                    "delta": {"type": "input_json_delta", "partial_json": '{"pattern": "*.p'},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            *_message_stop("tool_use"),
        ]
    )
    provider = _provider(_handler(body))

    events = await _collect(provider)

    completed = [e for e in events if e.type == "completed"][0]
    assert completed.response is not None
    assert completed.response.tool_calls is not None
    call = completed.response.tool_calls[0]
    assert call.arguments == {}
    assert call.arguments_error is not None
    assert '{"pattern": "*.p' in call.arguments_error


async def test_no_argument_tool_call_stays_valid() -> None:
    """A tool_use block with no argument text is a no-argument call, not a malformed one."""
    body = _sse(
        [
            _message_start("m1"),
            (
                "content_block_start",
                {
                    "type": "content_block_start",
                    "index": 0,
                    "content_block": {"type": "tool_use", "id": "toolu_1", "name": "cron_list", "input": {}},
                },
            ),
            ("content_block_stop", {"type": "content_block_stop", "index": 0}),
            *_message_stop("tool_use"),
        ]
    )
    provider = _provider(_handler(body))

    events = await _collect(provider)

    completed = [e for e in events if e.type == "completed"][0]
    assert completed.response is not None
    assert completed.response.tool_calls is not None
    assert completed.response.tool_calls[0].arguments == {}
    assert completed.response.tool_calls[0].arguments_error is None
