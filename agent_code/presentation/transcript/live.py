"""In-progress Live area state and Rich rendering: spinner, streaming buffer, and pending preview."""

from __future__ import annotations

import re

from rich.text import Text

from ..diff import diff_line_style
from ..output import StyleAndText
from ..textfit import fit_width
from ..theme import style
from ..wire import CommandPreview, DiffPreview, ToolCallProgress, WireEvent

PENDING_PREVIEW_MAX_LINES = 20
SPINNER_FRAMES = "⠋⠙⠹⠸⠼⠴⠦⠧⠇⠏"
SPINNER_STYLE = style("live.spinner")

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
            # Keep the spinner on one row: an over-long line would wrap and change the
            # Live panel's auto height whenever the activity name or elapsed width changes.
            spinner_line = fit_width(
                f"{spinner} {activity} · {elapsed}  esc to interrupt",
                columns,
            )
            lines.append(("class:spinner", spinner_line))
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
    """Return Live preview strings for confirmation-class and tool-progress wire events."""
    if isinstance(event, DiffPreview):
        return [f"⏸ diff {event.path} — waiting for approval"]
    if isinstance(event, CommandPreview):
        return [f"⏸ bash {event.command[:60]} — waiting for approval"]
    if isinstance(event, ToolCallProgress):
        first_line = next((line.strip() for line in event.text.splitlines() if line.strip()), "")
        if not first_line:
            return None
        return [f"… {event.name}: {first_line[:80]}"]
    return None


def _append_spinner_line(text: Text, piece: str) -> None:
    """Append a multi-toned spinner line (activity, elapsed time, and interrupt hint)."""
    if " · " not in piece:
        text.append(piece, style=SPINNER_STYLE)
        return
    head, rest = piece.split(" · ", 1)
    glyph, _, activity = head.partition(" ")
    text.append(glyph, style=SPINNER_STYLE)
    if activity:
        text.append(" ", style=style("live.spinner.sep"))
        text.append(activity, style=style("live.spinner.activity"))
    text.append(" · ", style=style("live.spinner.sep"))
    if "  " in rest:
        elapsed, hint = rest.split("  ", 1)
        text.append(elapsed, style=style("live.spinner.elapsed"))
        text.append(f"  {hint}", style=style("live.spinner.hint"))
    else:
        text.append(rest, style=style("live.spinner.elapsed"))


def _append_preview_line(text: Text, piece: str) -> None:
    """Append one Live preview line, separating the approval icon from its detail."""
    if piece.startswith("⏸"):
        text.append("⏸", style=style("diff.waiting"))
        rest = piece[1:]
        marker = " — "
        if marker in rest:
            head, tail = rest.split(marker, 1)
            text.append(head, style=style("live.preview"))
            text.append(marker, style=style("live.preview.sep"))
            text.append(tail, style=style("live.preview.hint"))
        else:
            text.append(rest, style=style("live.preview"))
        return
    if piece.startswith(("╭", "│", "╰")):
        text.append(piece, style=style("live.preview.box"))
        return
    text.append(piece, style=diff_line_style(piece))


def render_live(live: LiveArea, columns: int, now: float) -> Text:
    """Render the uncommitted LiveArea state into a Rich ``Text`` object."""
    text = Text()
    for kind, piece in live.formatted(columns, now):
        if "spinner" in kind:
            _append_spinner_line(text, piece)
        elif "preview" in kind:
            _append_preview_line(text, piece)
        elif "steer" in kind:
            text.append(piece, style=style("live.steer"))
        elif "queued" in kind:
            text.append(piece, style=style("live.queued"))
        else:
            text.append(piece)
    return text
