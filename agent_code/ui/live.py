"""In-progress Live area state: spinner, streaming paragraph buffer, and pending preview."""

from __future__ import annotations

import re

from ..output import StyleAndText
from ..wire import CommandPreview, DiffPreview, WireEvent
from .textfit import fit_width

PENDING_PREVIEW_MAX_LINES = 20
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"

_FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def format_elapsed(seconds: int) -> str:
    """Format elapsed turn time compactly (``5s``, ``1m 05s``)."""
    seconds = max(0, seconds)
    if seconds < 60:
        return f"{seconds}s"
    minutes, remainder = divmod(seconds, 60)
    return f"{minutes}m {remainder:02d}s"


class LiveArea:
    """Tracks in-flight turn state and incrementally commits closed paragraphs."""

    def __init__(self) -> None:
        self.turn_active = False
        self.turn_started_at: float = 0.0
        self.stream_pending: str = ""
        self.open_paragraph: list[str] = []
        self.pending_preview: list[str] = []
        self.queued_prompts: list[str] = []
        self.steering_prompts: list[str] = []
        self.active_tool: str | None = None
        self.spinner_frame = 0
        self._in_code_fence = False

    @staticmethod
    def _is_fence(line: str) -> bool:
        """Return True if ``line`` opens or closes a Markdown fenced code block."""
        return bool(_FENCE_RE.match(line))

    def feed_stream(self, text: str) -> list[str]:
        """Append streamed ``text`` and return any paragraphs closed by blank lines outside code fences."""
        committed: list[str] = []
        self.stream_pending += text
        *lines, self.stream_pending = self.stream_pending.split("\n")
        for line in lines:
            line = line.removesuffix("\r")
            in_fence = self._in_code_fence
            if line.strip():
                self.open_paragraph.append(line)
                if self._is_fence(line):
                    self._in_code_fence = not in_fence
            elif in_fence:
                if self.open_paragraph:
                    self.open_paragraph.append(line)
            elif self.open_paragraph:
                committed.append("\n".join(self.open_paragraph) + "\n\n")
                self.open_paragraph = []
        return committed

    def flush_paragraph(self, *, close_fence: bool = True) -> str:
        """Drain and return the currently open paragraph (including any partial trailing line)."""
        lines = list(self.open_paragraph)
        if self.stream_pending:
            lines.append(self.stream_pending)
            self.stream_pending = ""
        self.open_paragraph = []
        if close_fence:
            self._in_code_fence = False
        if not lines:
            return ""
        return "\n".join(lines) + "\n"

    def reset_stream(self) -> None:
        """Clear buffered streaming text."""
        self.stream_pending = ""
        self.open_paragraph = []

    def streaming_text(self) -> str:
        """Return the currently buffered open paragraph text (or empty string if none)."""
        lines = list(self.open_paragraph)
        pending = self.stream_pending.removesuffix("\r")
        if pending:
            lines.append(pending)
        text = "\n".join(lines)
        if not text.strip():
            return ""
        return text + "\n"

    def formatted(self, columns: int, now: float) -> list[StyleAndText]:
        """Build styled fragments for the uncommitted Live panel (spinner and pending preview)."""
        lines: list[StyleAndText] = []
        if self.turn_active:
            spinner = SPINNER_FRAMES[self.spinner_frame % len(SPINNER_FRAMES)]
            elapsed = format_elapsed(int(now - self.turn_started_at))
            activity = self.active_tool if self.active_tool else "thinking"
            lines.append(("class:spinner", f"{spinner} {activity} · {elapsed}  esc to interrupt"))
        for preview_line in self.pending_preview:
            lines.append(("class:preview", fit_width(preview_line, columns)))
        for steer_text in self.steering_prompts:
            summary = " ".join(steer_text.split())
            lines.append(("class:steer", fit_width(f'↪ steering: "{summary}"', columns)))
        for queued_text in self.queued_prompts:
            summary = " ".join(queued_text.split())
            lines.append(
                ("class:queued", fit_width(f'⏳ queued: "{summary}"  (ctrl+j to steer)', columns))
            )

        out: list[StyleAndText] = [("", "\n")] if self.turn_active else []
        for index, (role, text) in enumerate(lines):
            suffix = "\n" if index < len(lines) - 1 else ""
            out.append((role, text + suffix))
        return out


def cap_preview_lines(lines: list[str], max_lines: int = PENDING_PREVIEW_MAX_LINES) -> list[str]:
    """Clip a preview line list to ``max_lines``, appending an omission count on overflow."""
    if len(lines) <= max_lines:
        return lines
    omitted = len(lines) - max_lines
    return [*lines[:max_lines], f"... ({omitted} lines omitted)"]


def preview_lines(event: WireEvent) -> list[str] | None:
    """Return one-line Live preview strings for confirmation-class wire events."""
    if isinstance(event, DiffPreview):
        return [f"⏸ diff {event.path} — waiting for approval"]
    if isinstance(event, CommandPreview):
        return [f"⏸ bash {event.command[:60]} — waiting for approval"]
    return None
