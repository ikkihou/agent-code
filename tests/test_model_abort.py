"""Cancellation must not depend on ``stream.close()`` waking a blocked read.

A stalled SSE server leaves the SDK's ``iter_lines()`` blocked even after ``close()``
returns, which used to pin the worker thread (the REPL spinner stayed on "thinking" and
Esc did nothing). The provider now consumes the stream on a daemon reader thread and
polls the abort signal, so the agent loop returns even when the socket read does not.
"""

from __future__ import annotations

import threading
import time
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
    """Yields one delta, then blocks in a read that ``close()`` cannot wake."""

    def __init__(self) -> None:
        self.release = threading.Event()
        self.closed = False

    def __iter__(self) -> Any:
        yield _Event("content_block_delta", _Delta("text_delta", "hello"))
        self.release.wait(5)

    def close(self) -> None:
        self.closed = True

    def get_final_message(self) -> Any:  # pragma: no cover - abort never reaches it
        raise AssertionError("get_final_message must not run on the abort path")


class _StreamManager:
    def __init__(self, stream: _StallingStream) -> None:
        self._stream = stream

    def __enter__(self) -> _StallingStream:
        return self._stream

    def __exit__(self, *exc: object) -> None:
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


def test_abort_returns_promptly_when_the_stream_read_stalls() -> None:
    stream = _StallingStream()
    provider = _provider(stream)
    signal = threading.Event()
    aborted = threading.Event()

    def consume() -> None:
        try:
            for event in provider.complete_stream(
                [{"role": "user", "content": "hi"}], signal=signal
            ):
                if event.type == "text_delta":
                    threading.Timer(0.05, signal.set).start()
        except ModelRequestAborted:
            aborted.set()

    worker = threading.Thread(target=consume, daemon=True)
    started = time.monotonic()
    worker.start()
    worker.join(timeout=2)
    stream.release.set()

    assert aborted.is_set()
    assert not worker.is_alive()
    assert time.monotonic() - started < 1.5


def test_bash_run_sync_aborts_promptly_when_signal_is_set(tmp_path: Any) -> None:
    import sys

    from agent_code.shell_runner import run_sync

    signal = threading.Event()
    threading.Timer(0.1, signal.set).start()
    started = time.monotonic()
    out = run_sync(
        f'"{sys.executable}" -c "import time; time.sleep(10)"',
        tmp_path,
        timeout=15,
        signal=signal,
    )
    elapsed = time.monotonic() - started
    assert out == "error: command interrupted by user"
    assert elapsed < 3.0
