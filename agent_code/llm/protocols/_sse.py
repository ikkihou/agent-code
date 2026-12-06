"""Async SSE line parsing shared by the OpenAI-family and Gemini protocol adapters.

One small, explicitly-tested reader: the official SDKs are deliberately not used for
the OpenAI ecosystem because the compatibility surface (DeepSeek, Qwen, vLLM,
llama.cpp) behaves too unevenly for a vendor SDK's presets. All adapters share this
parser; each maps parsed SSE events onto canonical ModelStreamEvent itself.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from dataclasses import dataclass
from typing import Any

import httpx


@dataclass(frozen=True)
class SseEvent:
    """One parsed server-sent event: event name (often empty) and raw data payload."""

    event: str
    data: str

    def json(self) -> Any:
        """Parse the data payload as JSON."""
        return json.loads(self.data)


async def iter_sse_events(
    response: httpx.Response,
    *,
    signal: Any = None,
) -> AsyncIterator[SseEvent]:
    """Yield SSE events from an in-flight httpx streaming response.

    Handles CRLF/LF framing, multi-line ``data:`` accumulation, and ``[DONE]``
    termination. ``signal.is_set()`` is checked between chunks so an abort stops
    reading promptly; the caller is responsible for closing the response.
    """
    buffer = ""
    event_name = ""
    data_lines: list[str] = []

    async for chunk in response.aiter_text():
        if signal is not None and signal.is_set():
            break
        buffer += chunk
        while "\n" in buffer:
            line, buffer = buffer.split("\n", 1)
            line = line.rstrip("\r")
            if line == "":  # blank line dispatches the accumulated event
                if data_lines:
                    yield SseEvent(event_name, "\n".join(data_lines))
                    event_name = ""
                    data_lines = []
                continue
            if line.startswith(":"):  # comment / keepalive
                continue
            if line.startswith("event:"):
                event_name = line[6:].strip()
            elif line.startswith("data:"):
                data_lines.append(line[5:].lstrip(" "))
            else:
                data_lines.append(line)

    if data_lines:  # stream ended without a final blank line
        yield SseEvent(event_name, "\n".join(data_lines))


def openai_done(data: str) -> bool:
    """Return True when an OpenAI-family stream signals termination with ``[DONE]``."""
    return data.strip() == "[DONE]"
