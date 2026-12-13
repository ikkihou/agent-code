"""Retry policy shared by the hand-written (httpx) protocol adapters.

A transient failure -- a refused connection, a timeout before any headers arrived,
HTTP 429, or a 5xx -- used to end the whole agent run. Every one of those happens
before the provider produced anything, so the request can simply be sent again.

Once the response body is streaming, nothing here is involved: partial output has
already been shown to the user and replaying the request would duplicate it.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import httpx

from ..base import _ABORT_POLL_S, CancellationSignal, ModelRequestAborted

MAX_RETRIES = 2
BASE_DELAY_S = 1.0
MAX_DELAY_S = 60.0

#: Statuses worth sending again: the request was not processed, or the server failed.
RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504})

#: Transport failures raised by ``client.send`` before any response headers arrived.
RETRYABLE_ERRORS = (httpx.TimeoutException, httpx.NetworkError, httpx.RemoteProtocolError)


def backoff_delay(attempt: int) -> float:
    """Return the exponential backoff for a zero-based ``attempt`` index."""
    return min(BASE_DELAY_S * 2**attempt, MAX_DELAY_S)


def retry_after_seconds(response: httpx.Response) -> float | None:
    """Return the wait a server asked for in ``Retry-After`` (seconds or HTTP-date)."""
    raw = response.headers.get("retry-after")
    if not raw:
        return None
    raw = raw.strip()
    try:
        return max(0.0, float(raw))
    except ValueError:
        pass
    try:
        when = parsedate_to_datetime(raw)
    except (TypeError, ValueError):
        return None
    if when is None:
        return None
    if when.tzinfo is None:
        when = when.replace(tzinfo=timezone.utc)
    return max(0.0, (when - datetime.now(timezone.utc)).total_seconds())


async def sleep_with_signal(delay: float, signal: CancellationSignal | None) -> None:
    """Sleep for ``delay`` seconds, raising ``ModelRequestAborted`` as soon as aborted."""
    remaining = delay
    while remaining > 0:
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()
        step = min(remaining, _ABORT_POLL_S)
        await asyncio.sleep(step)
        remaining -= step
    if signal is not None and signal.is_set():
        raise ModelRequestAborted()


async def send_with_retry(
    client: httpx.AsyncClient,
    request: httpx.Request,
    *,
    signal: CancellationSignal | None = None,
    max_retries: int = MAX_RETRIES,
) -> httpx.Response:
    """Send a streaming request, repeating it while the failure is still retryable.

    Returns the response once it is accepted or no retry applies; the caller still
    owns ``raise_for_status()``. A server-requested wait longer than ``MAX_DELAY_S``
    is not waited out -- the response is returned so the run fails with the real
    status instead of stalling for minutes.
    """
    for attempt in range(max_retries + 1):
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()
        try:
            response = await client.send(request, stream=True)
        except RETRYABLE_ERRORS:
            if attempt >= max_retries:
                raise
            await sleep_with_signal(backoff_delay(attempt), signal)
            continue

        if attempt >= max_retries or response.status_code not in RETRYABLE_STATUS:
            return response

        delay = retry_after_seconds(response)
        if delay is not None and delay > MAX_DELAY_S:
            return response
        await response.aclose()
        await sleep_with_signal(delay if delay is not None else backoff_delay(attempt), signal)

    raise AssertionError("unreachable: the retry loop always returns or raises")
