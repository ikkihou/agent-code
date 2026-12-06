"""Cancellation must not depend on threads waking a blocked read.

A stalled SSE server used to pin the reader thread even after ``close()``; with the
async provider, ``asyncio.wait_for`` cancels the pending read on abort, so the agent
loop returns even when the socket read does not.
"""

from __future__ import annotations

import asyncio
import threading
import time
from collections.abc import AsyncIterator
from typing import Any, cast

from agent_code.model import AnthropicProvider, ModelRequestAborted


class _Delta:
    def __init__(self, type_: str, text: str) -> None:
        self.type = type_
        self.text = text


class _Event:
    def __init__(self, type_: str, delta: _Delta | None = None) -> None:
        self.type = type_
        self.delta = delta


class _StallingStream:
    """Yields one delta, then stalls in a read that only abort can cancel."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.closed = False

    def __aiter__(self) -> AsyncIterator[Any]:
        return self

    def __anext__(self) -> Any:
        return asyncio.ensure_future(self._next())

    async def _next(self) -> Any:
        if not getattr(self, "_emitted", False):
            self._emitted = True
            return _Event("content_block_delta", _Delta("text_delta", "hello"))
        await asyncio.to_thread(self.release.wait, 5)
        raise AssertionError("stalled read should be cancelled by abort, not resumed")

    def close(self) -> None:
        self.closed = True

    def get_final_message(self) -> Any:  # pragma: no cover - abort never reaches it
        raise AssertionError("get_final_message must not run on the abort path")


class _StreamManager:
    def __init__(self, stream: _StallingStream) -> None:
        self._stream = stream

    async def __aenter__(self) -> _StallingStream:
        return self._stream

    async def __aexit__(self, *exc: object) -> None:
        self._stream.close()


class _Messages:
    def __init__(self, stream: _StallingStream) -> None:
        self._stream = stream

    def stream(self, **kwargs: Any) -> _StreamManager:
        return _StreamManager(self._stream)


class _Client:
    def __init__(self, stream: _StallingStream) -> None:
        self.messages = _Messages(stream)


def _provider(stream: _StallingStream) -> AnthropicProvider:
    provider = object.__new__(AnthropicProvider)
    provider.model = "mock"
    provider.max_tokens = 1024
    provider.thinking_budget = None
    provider.base_url = "http://example.invalid"
    provider.client = cast(Any, _Client(stream))
    return provider


async def test_abort_returns_promptly_when_the_stream_read_stalls() -> None:
    stream = _StallingStream()
    provider = _provider(stream)
    signal = threading.Event()
    aborted = threading.Event()
    released = threading.Event()

    async def consume() -> None:
        try:
            async for event in provider.complete_stream(
                [{"role": "user", "content": "hi"}], signal=signal
            ):
                if event.type == "text_delta":
                    # Abort after the first delta lands; the next read is stalled.
                    loop = asyncio.get_running_loop()
                    loop.call_later(0.05, signal.set)
                    loop.call_later(0.05, released.set)
        except ModelRequestAborted:
            aborted.set()

    started = time.monotonic()
    await asyncio.wait_for(asyncio.create_task(consume()), timeout=2.0)
    stream.release.set()

    assert aborted.is_set()
    assert time.monotonic() - started < 1.5
    assert released.is_set()


async def test_bash_run_sync_aborts_promptly_when_signal_is_set(tmp_path: Any) -> None:
    import sys

    from agent_code.shell_runner import run_sync

    signal = threading.Event()
    threading.Timer(0.1, signal.set).start()
    started = time.monotonic()
    out = await run_sync(
        f'"{sys.executable}" -c "import time; time.sleep(10)"',
        tmp_path,
        timeout=15,
        signal=signal,
    )
    elapsed = time.monotonic() - started
    assert out == "error: command interrupted by user"
    assert elapsed < 3.0
