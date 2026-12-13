"""Deterministic in-memory model provider for local testing."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

from ..context import TokenUsage, estimate_messages_tokens
from .base import (
    CancellationSignal,
    ModelRequestAborted,
    ModelResponse,
    ModelStreamEvent,
)
from .transform import ProtocolConstraints


class MockProvider:
    """Deterministic in-memory model provider for local testing."""

    constraints = ProtocolConstraints(provider="mock", replay_thinking="never")

    async def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
    ) -> ModelResponse:
        """Return a completion by consuming the mock stream."""
        async for event in self.complete_stream(messages, tools, system):
            if event.type == "completed" and event.response is not None:
                return event.response
        raise RuntimeError("provider stream ended without a completed response")

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Yield a canned text delta and completed response with deterministic token usage."""
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        usage = TokenUsage(input_tokens=estimate_messages_tokens(messages) + 50)
        response = ModelResponse(text="I am MockProvider; you said: mocking", usage=usage)
        yield ModelStreamEvent(type="text_delta", text=response.text)

        if signal is not None and signal.is_set():
            raise ModelRequestAborted()
        yield ModelStreamEvent(type="completed", response=response)
