"""Core agent lifecycle events decoupled from UI wire notifications."""

from __future__ import annotations

import inspect
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass, field
from typing import Any, Literal


@dataclass(frozen=True)
class AgentStart:
    """Emitted when an agent loop run begins."""

    type: Literal["agent_start"] = "agent_start"


@dataclass(frozen=True)
class AgentEnd:
    """Emitted when an agent loop run finishes."""

    messages: list[dict[str, Any]] = field(default_factory=list)
    type: Literal["agent_end"] = "agent_end"


@dataclass(frozen=True)
class StepStart:
    """Emitted at the start of one loop step (one provider request plus its tools)."""

    type: Literal["step_start"] = "step_start"


@dataclass(frozen=True)
class StepEnd:
    """Emitted after an assistant message and all of its tool results complete."""

    message: Mapping[str, Any]
    tool_results: list[dict[str, Any]] = field(default_factory=list)
    type: Literal["step_end"] = "step_end"


@dataclass(frozen=True)
class MessageStart:
    """Emitted when a system, user, assistant, tool_result, or custom message begins."""

    message: Mapping[str, Any]
    type: Literal["message_start"] = "message_start"


@dataclass(frozen=True)
class MessageUpdate:
    """Emitted as streaming deltas arrive for the in-flight assistant message."""

    message: Mapping[str, Any]
    delta_type: Literal["text_delta", "thinking_delta"]
    delta: str
    type: Literal["message_update"] = "message_update"


@dataclass(frozen=True)
class MessageEnd:
    """Emitted when a message is finalized and committed to the transcript.

    The loop emits this exactly once per newly committed message; listeners can use it
    as the single commit boundary for persistence and budget accounting.
    """

    message: Mapping[str, Any]
    type: Literal["message_end"] = "message_end"


@dataclass(frozen=True)
class ToolExecutionStart:
    """Emitted before a tool call enters preparation and execution."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    type: Literal["tool_execution_start"] = "tool_execution_start"


@dataclass(frozen=True)
class ToolExecutionUpdate:
    """Emitted when an executing tool reports a partial update via ``on_update``."""

    tool_call_id: str
    tool_name: str
    args: dict[str, Any]
    partial_result: Any
    type: Literal["tool_execution_update"] = "tool_execution_update"


@dataclass(frozen=True)
class ToolExecutionEnd:
    """Emitted when a tool call finishes (executed, blocked, failed, or skipped)."""

    tool_call_id: str
    tool_name: str
    result: Any
    is_error: bool
    duration_ms: int | float | None = None
    outcome: str = ""
    type: Literal["tool_execution_end"] = "tool_execution_end"


AgentEvent = (
    AgentStart
    | AgentEnd
    | StepStart
    | StepEnd
    | MessageStart
    | MessageUpdate
    | MessageEnd
    | ToolExecutionStart
    | ToolExecutionUpdate
    | ToolExecutionEnd
)

AgentEventSink = Callable[[AgentEvent], Awaitable[None] | None]


async def emit_event(emit: AgentEventSink | None, event: AgentEvent) -> None:
    """Invoke ``emit`` with ``event``, awaiting async sinks."""
    if emit is None:
        return
    result = emit(event)
    if inspect.isawaitable(result):
        await result
