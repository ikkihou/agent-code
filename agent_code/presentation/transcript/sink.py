"""Frontend-agnostic state machine converting wire event batches into ordered TranscriptItems."""

from __future__ import annotations

import time

from ..output import OutputChunk, ThinkingItem, ToolCallItem, TranscriptItem
from ..wire import (
    TextDelta,
    ThinkingDelta,
    ToolCallCompleted,
    ToolCallStarted,
    TurnEnded,
    TurnStarted,
    WireEvent,
)
from .events import event_to_chunks, tool_outcome
from .live import LiveArea, preview_lines


def _count_label(count: int, singular: str, plural: str) -> str:
    """Format a category count with the singular or plural noun."""
    return f"{count} {singular if count == 1 else plural}"


def step_summary_parts(
    *,
    commands: int = 0,
    edits: int = 0,
    thoughts: int = 0,
    reads: int = 0,
    tools: int = 0,
) -> list[tuple[str, str]]:
    """Return ``(kind, text)`` parts for a step summary in canonical category order."""
    categories = (
        ("commands", commands, "command", "commands"),
        ("edits", edits, "edit", "edits"),
        ("thoughts", thoughts, "thought", "thoughts"),
        ("reads", reads, "read", "reads"),
        ("tools", tools, "tool", "tools"),
    )
    return [
        (kind, _count_label(count, singular, plural))
        for kind, count, singular, plural in categories
        if count > 0
    ]


def format_step_title(
    *,
    commands: int = 0,
    edits: int = 0,
    thoughts: int = 0,
    reads: int = 0,
    tools: int = 0,
) -> str:
    """Format the summary label for a StepBlock (e.g. ``5 commands, 6 thoughts, 5 reads``)."""
    parts = step_summary_parts(
        commands=commands,
        edits=edits,
        thoughts=thoughts,
        reads=reads,
        tools=tools,
    )
    if not parts:
        return "0 steps"
    return ", ".join(text for _, text in parts)


class TranscriptSink:
    """Folds wire event batches into ordered render items while maintaining LiveArea state."""

    def __init__(self) -> None:
        self.live = LiveArea()
        self.thinking: list[str] = []
        self.thinking_started_at: float = 0.0
        self.thinking_last_at: float = 0.0
        self.active_tools: dict[str, tuple[str, str, str]] = {}

    def handle_batch(self, batch: list[WireEvent]) -> list[TranscriptItem]:
        """Process a batch of wire events and return items ready to commit to scrollback."""
        commit: list[TranscriptItem] = []
        for event in batch:
            self._handle_event(event, commit)
        return commit

    def _handle_event(self, event: WireEvent, commit: list[TranscriptItem]) -> None:
        """Advance state for a single wire event and append any finished items to ``commit``."""
        if isinstance(event, ThinkingDelta):
            if not self.thinking:
                self._flush_prose(commit)
            if event.at:
                if not self.thinking_started_at:
                    self.thinking_started_at = event.at
                self.thinking_last_at = event.at
            self.thinking.append(event.text)
            return

        if isinstance(event, TextDelta):
            self._flush_thinking(commit)
            for paragraph in self.live.feed_stream(event.text):
                commit.append(OutputChunk(paragraph, format="markdown"))
            return

        if isinstance(event, ToolCallStarted):
            self._flush_thinking(commit)
            self._flush_prose(commit)
            self.active_tools[event.call_id] = (
                event.name,
                event.args_preview,
                event.args_full,
            )
            self._sync_active_tool()
            return

        if isinstance(event, ToolCallCompleted):
            self._flush_thinking(commit)
            self._flush_prose(commit)
            name, args_preview, args_full = self.active_tools.pop(
                event.call_id,
                (event.name, "", ""),
            )
            self._sync_active_tool()
            self.live.pending_preview = []
            commit.append(
                ToolCallItem(
                    name=name,
                    args_preview=args_preview,
                    status=tool_outcome(event),
                    args_full=args_full,
                    result=event.result,
                )
            )
            return

        if isinstance(event, TurnStarted):
            self._flush_thinking(commit)
            self._flush_prose(commit, close_fence=True)
            self.live.turn_active = True
            self.live.turn_started_at = time.monotonic()
            self.live.reset_stream()
            self.live.active_tool = None
            self.active_tools.clear()
            return

        if isinstance(event, TurnEnded):
            self._flush_thinking(commit)
            self._flush_prose(commit, trailing_blank=False, close_fence=True)
            self.live.turn_active = False
            self.live.active_tool = None
            self.live.pending_preview = []
            self.active_tools.clear()
            return

        self._flush_thinking(commit)
        self._flush_prose(commit)
        preview = preview_lines(event)
        if preview is not None:
            self.live.pending_preview = preview
            return
        commit.extend(event_to_chunks(event))

    def _sync_active_tool(self) -> None:
        """Update ``live.active_tool`` to summarize currently in-flight tool calls."""
        if not self.active_tools:
            self.live.active_tool = None
            return
        names = [entry[0] for entry in self.active_tools.values()]
        if len(names) == 1:
            self.live.active_tool = names[0]
        else:
            self.live.active_tool = f"{names[0]} (+{len(names) - 1} more)"

    def _flush_thinking(self, commit: list[TranscriptItem]) -> None:
        """Close the current thinking buffer and append a ThinkingItem to ``commit``."""
        if not self.thinking:
            return
        text = "".join(self.thinking)
        duration = (
            max(0.0, self.thinking_last_at - self.thinking_started_at)
            if self.thinking_started_at and self.thinking_last_at
            else 0.0
        )
        self.thinking = []
        self.thinking_started_at = 0.0
        self.thinking_last_at = 0.0
        if text.strip():
            commit.append(ThinkingItem(text, duration=duration))

    def _flush_prose(
        self,
        commit: list[TranscriptItem],
        *,
        trailing_blank: bool = True,
        close_fence: bool = False,
    ) -> None:
        """Flush any open paragraph from LiveArea into ``commit``."""
        tail = self.live.flush_paragraph(close_fence=close_fence)
        if not tail.strip():
            return
        text = tail.rstrip("\n") + "\n\n" if trailing_blank else tail
        commit.append(OutputChunk(text, format="markdown"))
