"""Structured event channel decoupling the agent loop from UI frontends."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass


@dataclass(frozen=True)
class TextDelta:
    """Raw streaming text increment from the model."""

    text: str


@dataclass(frozen=True)
class ThinkingDelta:
    """Raw extended-thinking increment with optional producer monotonic timestamp."""

    text: str
    at: float = 0.0


@dataclass(frozen=True)
class Line:
    """Single notification line (status, hook, or error), optionally containing Rich markup."""

    text: str
    markup: bool = False


@dataclass(frozen=True)
class PromptEcho:
    """User or scheduled cron prompt echo."""

    text: str


@dataclass(frozen=True)
class ToolCallStarted:
    """Notification that a tool call has started executing."""

    call_id: str
    name: str
    args_preview: str
    args_full: str = ""


@dataclass(frozen=True)
class ToolCallCompleted:
    """Notification that a tool call has settled (succeeded, errored, declined, or skipped)."""

    call_id: str
    name: str
    is_error: bool = False
    outcome: str = ""
    result: str = ""


@dataclass(frozen=True)
class DiffPreview:
    """Unified diff preview for a pending file write or edit."""

    path: str
    old: str
    new: str


@dataclass(frozen=True)
class CommandPreview:
    """Shell command preview awaiting user confirmation."""

    command: str


@dataclass(frozen=True)
class ContextCompacted:
    """Notification that conversation history was compacted."""

    before_ratio: float
    after_ratio: float
    summarized_messages: int

    def describe(self) -> str:
        """Format a human-readable summary of the compaction."""
        return (
            f"context compacted: {self.before_ratio:.0%} → {self.after_ratio:.0%} "
            f"({self.summarized_messages} messages summarized)"
        )


@dataclass(frozen=True)
class TurnStarted:
    """Notification that an agent turn has begun."""


@dataclass(frozen=True)
class TurnEnded:
    """Notification that an agent turn has finished."""


WireEvent = (
    TextDelta
    | ThinkingDelta
    | Line
    | PromptEcho
    | ToolCallStarted
    | ToolCallCompleted
    | DiffPreview
    | CommandPreview
    | ContextCompacted
    | TurnStarted
    | TurnEnded
)

EventSink = Callable[[list[WireEvent]], None]


class Wire:
    """Thread-safe one-way event channel from the agent loop to a frontend consumer."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: list[WireEvent] = []
        self.sink: EventSink | None = None
        self.notify: Callable[[], None] | None = None

    def send(self, event: WireEvent) -> None:
        """Enqueue an event, coalescing adjacent TextDeltas, and notify or flush to sink."""
        with self._lock:
            if (
                isinstance(event, TextDelta)
                and self._pending
                and isinstance(self._pending[-1], TextDelta)
            ):
                self._pending[-1] = TextDelta(self._pending[-1].text + event.text)
            else:
                self._pending.append(event)
        notify = self.notify
        if notify is not None:
            notify()
            return
        sink = self.sink
        if sink is not None:
            batch = self.drain()
            if batch:
                sink(batch)

    def drain(self) -> list[WireEvent]:
        """Atomically remove and return all pending events in send order."""
        with self._lock:
            batch, self._pending = self._pending, []
            return batch
