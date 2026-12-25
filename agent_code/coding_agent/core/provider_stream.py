"""Provider streaming helper for the subagent loop."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

from agent_code.llm import (
    ANTHROPIC_CONSTRAINTS,
    CancellationSignal,
    ModelProvider,
    ModelStreamEvent,
    ProtocolConstraints,
    transform_messages,
)


async def provider_stream(
    provider: ModelProvider,
    messages: list[dict[str, Any]],
    tools: list[Any],
    system_prompt: str | None,
    signal: CancellationSignal | None = None,
) -> AsyncIterator[ModelStreamEvent]:
    """Transform canonical LLM messages for ``provider`` and stream completion events."""
    constraints = getattr(provider, "constraints", None) or ANTHROPIC_CONSTRAINTS
    assert isinstance(constraints, ProtocolConstraints)
    outbound = transform_messages(messages, constraints)
    async for event in provider.complete_stream(
        outbound,
        tools,
        system_prompt,
        signal=signal,
    ):
        yield event


__all__ = ["provider_stream"]
