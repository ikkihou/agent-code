"""Provider seam: streaming completion protocol shared by all adapters."""

from __future__ import annotations

from collections.abc import AsyncIterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, Protocol

from ..context import TokenUsage
from .types import ToolCall

_ABORT_POLL_S = 0.05


@dataclass
class ToolResult:
    """Observation returned from executing a tool call."""

    tool_call_id: str = ""
    content: str = ""
    is_error: bool = False
    details: Any = None
    structured_content: Any = None
    usage: TokenUsage | None = None
    duration_ms: int | float | None = None
    terminate: bool = False
    outcome: str = ""


@dataclass
class ModelResponse:
    """Normalized model completion with optional tool calls and token usage.

    ``assistant_content`` is the canonical (Anthropic-shaped) content block list for
    replaying this response in conversation history; ``text`` and ``tool_calls`` are
    derived conveniences for the agent loop.
    """

    text: str | None = None
    tool_calls: list[ToolCall] | None = None
    assistant_content: list[dict[str, Any]] | None = None
    stop_reason: str = "end_turn"
    usage: TokenUsage | None = None


class CancellationSignal(Protocol):
    """Cancellation contract satisfied by ``threading.Event``."""

    def is_set(self) -> bool: ...


class ModelRequestAborted(RuntimeError):
    """Raised when an in-flight model request is cancelled by the user."""


@dataclass(frozen=True)
class ModelStreamEvent:
    """Incremental event yielded by a streaming model completion."""

    type: Literal["text_delta", "thinking_delta", "completed"]
    text: str | None = None
    response: ModelResponse | None = None


class ModelProvider(Protocol):
    """Streaming completion interface consumed by the agent loop.

    Providers must not be cached across event loops; construct one per turn.
    """

    def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> AsyncIterator[ModelStreamEvent]: ...
