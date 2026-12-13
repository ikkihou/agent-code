"""Retry policy tests for the hand-written protocol adapters.

Only failures that happen before any output was produced are retried: a refused
connection, a timeout before headers, HTTP 429, or a 5xx. Once the body is
streaming, a failure is final.
"""

from __future__ import annotations

from typing import Any

import httpx
import pytest

from agent_code.llm.base import ModelRequestAborted
from agent_code.llm.protocols._retry import (
    MAX_RETRIES,
    backoff_delay,
    retry_after_seconds,
    send_with_retry,
    sleep_with_signal,
)


class _Signal:
    def __init__(self) -> None:
        self._set = False

    def set(self) -> None:
        self._set = True

    def is_set(self) -> bool:
        return self._set


def _request() -> httpx.Request:
    return httpx.Request("POST", "https://mock.local/v1/chat/completions", json={})


def _client(handler: Any) -> httpx.AsyncClient:
    return httpx.AsyncClient(transport=httpx.MockTransport(handler))


def _no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    """Replace the retry sleep with a recorder so tests do not wait."""
    delays: list[float] = []

    async def fake_sleep(delay: float, signal: Any = None) -> None:
        delays.append(delay)

    monkeypatch.setattr("agent_code.llm.protocols._retry.sleep_with_signal", fake_sleep)
    return delays


def test_backoff_is_exponential() -> None:
    assert backoff_delay(0) == 1.0
    assert backoff_delay(1) == 2.0
    assert backoff_delay(2) == 4.0


def test_retry_after_seconds_parses_seconds() -> None:
    response = httpx.Response(429, headers={"retry-after": "3"})
    assert retry_after_seconds(response) == 3.0


def test_retry_after_seconds_parses_http_date() -> None:
    response = httpx.Response(503, headers={"retry-after": "Wed, 21 Oct 2015 07:28:00 GMT"})
    # A date in the past means "retry now", never a negative wait.
    assert retry_after_seconds(response) == 0.0


def test_retry_after_seconds_ignores_garbage() -> None:
    assert retry_after_seconds(httpx.Response(429, headers={"retry-after": "soon"})) is None
    assert retry_after_seconds(httpx.Response(429)) is None


async def test_sleep_with_signal_raises_as_soon_as_aborted() -> None:
    signal = _Signal()
    signal.set()
    with pytest.raises(ModelRequestAborted):
        await sleep_with_signal(30.0, signal)


async def test_429_is_retried_then_succeeds(monkeypatch: pytest.MonkeyPatch) -> None:
    delays = _no_sleep(monkeypatch)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            return httpx.Response(429, headers={"retry-after": "2"})
        return httpx.Response(200, text="ok")

    async with _client(handler) as client:
        response = await send_with_retry(client, _request())

    assert response.status_code == 200
    assert attempts == 2
    assert delays == [2.0]  # the server's Retry-After wins over the backoff


async def test_5xx_is_retried_with_backoff(monkeypatch: pytest.MonkeyPatch) -> None:
    delays = _no_sleep(monkeypatch)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(503) if attempts == 1 else httpx.Response(200, text="ok")

    async with _client(handler) as client:
        response = await send_with_retry(client, _request())

    assert response.status_code == 200
    assert attempts == 2
    assert delays == [backoff_delay(0)]


async def test_transport_error_is_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_sleep(monkeypatch)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise httpx.ConnectError("refused", request=request)
        return httpx.Response(200, text="ok")

    async with _client(handler) as client:
        response = await send_with_retry(client, _request())

    assert response.status_code == 200
    assert attempts == 2


async def test_retries_stop_after_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_sleep(monkeypatch)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(500)

    async with _client(handler) as client:
        response = await send_with_retry(client, _request())

    # The last response is handed back so the caller reports the real status.
    assert response.status_code == 500
    assert attempts == MAX_RETRIES + 1


async def test_transport_error_propagates_after_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    _no_sleep(monkeypatch)
    attempts = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        raise httpx.ConnectTimeout("timed out", request=request)

    async with _client(handler) as client:
        with pytest.raises(httpx.ConnectTimeout):
            await send_with_retry(client, _request())

    assert attempts == MAX_RETRIES + 1


async def test_client_errors_are_not_retried() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(400, json={"error": "bad request"})

    async with _client(handler) as client:
        response = await send_with_retry(client, _request())

    assert response.status_code == 400
    assert attempts == 1


async def test_long_retry_after_is_not_waited_out(monkeypatch: pytest.MonkeyPatch) -> None:
    delays = _no_sleep(monkeypatch)
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(429, headers={"retry-after": "3600"})

    async with _client(handler) as client:
        response = await send_with_retry(client, _request())

    assert response.status_code == 429
    assert attempts == 1
    assert delays == []


async def test_abort_before_sending_raises_without_a_request() -> None:
    attempts = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal attempts
        attempts += 1
        return httpx.Response(200)

    signal = _Signal()
    signal.set()
    async with _client(handler) as client:
        with pytest.raises(ModelRequestAborted):
            await send_with_retry(client, _request(), signal=signal)

    assert attempts == 0
