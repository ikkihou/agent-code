"""Rich ``Text`` renderers for OutputChunks, LiveArea, and the bottom status bar."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text

from ..output import OutputChunk, StyleAndText, chunk_fragments, pad_full_width
from ..runtime import RuntimeState
from ..theme import style
from .gitinfo import GitInfo
from .live import LiveArea
from .status import bottom_toolbar

SPINNER_STYLE = style("live.spinner")

_STATUS_COLORS: dict[str, str] = {
    "mode.default": style("status.mode.default"),
    "mode.edits": style("status.mode.edits"),
    "mode.plan": style("status.mode.plan"),
    "mode.full": style("status.mode.full"),
    "seg.branch.dirty": style("status.branch.dirty"),
    "seg.branch": style("status.branch"),
    "seg.project": style("status.project"),
    "seg.cwd": style("status.cwd"),
    "seg.model": style("status.model"),
    "seg.provider": style("status.provider"),
    "seg.sep": style("status.sep"),
    "seg.ctx": style("status.ctx"),
    "ctx.hot": style("status.ctx.hot"),
    "ctx.critical": style("status.ctx.critical"),
}
_STATUS_FG = style("status.fg")


def chunk_to_text(chunk: OutputChunk, width: int | None = None) -> Text:
    """Convert an OutputChunk into a Rich ``Text`` object wrapped/padded to ``width``."""
    fragments = chunk_fragments(chunk, width=width)
    if chunk.full_width and width is not None:
        fragments = pad_full_width(fragments, width)
    text = Text()
    for frag_style, piece in fragments:
        text.append(piece, style=frag_style)
    return text


def diff_line_role(line: str) -> str:
    """Return the semantic role for a unified diff or preview line."""
    if line.startswith("---") or line.startswith("+++"):
        return "diff.meta"
    if line.startswith("+"):
        return "diff.add"
    if line.startswith("-"):
        return "diff.remove"
    if line.startswith("@@"):
        return "diff.hunk"
    if line.startswith("⏸"):
        return "diff.waiting"
    if line.startswith(("╭", "│", "╰")):
        return "diff.box"
    return "diff.context"


def diff_line_style(line: str) -> str:
    """Return the Rich inline style for a unified diff or preview line."""
    return style(diff_line_role(line))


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


def _append_context_segment(text: Text, piece: str, base_color: str) -> None:
    """Render the context progress bar ``[####------] 42% (100K)`` with two-tone gauge colors."""
    open_idx = piece.find("[")
    close_idx = piece.find("]", open_idx + 1)
    if open_idx < 0 or close_idx < 0:
        text.append(piece, style=base_color)
        return
    text.append(piece[:open_idx], style=base_color)
    text.append("[", style=style("status.ctx.bracket"))
    inside = piece[open_idx + 1 : close_idx]
    filled = inside.count("#")
    empty = len(inside) - filled
    if filled > 0:
        text.append("#" * filled, style=f"bold {base_color}")
    if empty > 0:
        text.append("-" * empty, style=style("status.ctx.bracket"))
    text.append("]", style=style("status.ctx.bracket"))
    tail = piece[close_idx + 1 :]
    paren_idx = tail.find("(")
    if paren_idx >= 0:
        text.append(tail[:paren_idx], style=f"bold {base_color}")
        text.append(tail[paren_idx:], style=style("status.ctx.detail"))
    else:
        text.append(tail, style=base_color)


def render_status(
    state: RuntimeState,
    *,
    cwd: Path | None = None,
    git: GitInfo | None = None,
    width: int = 0,
) -> Text:
    """Render the bottom status bar into a Rich ``Text`` object."""
    text = Text()
    for kind, piece in bottom_toolbar(state, cwd=cwd, git=git, width=width):
        color = _STATUS_FG
        is_ctx = False
        for token, token_color in _STATUS_COLORS.items():
            if token in kind:
                color = token_color
                is_ctx = token in ("seg.ctx", "ctx.hot", "ctx.critical")
                break
        if is_ctx:
            _append_context_segment(text, piece, color.removeprefix("bold "))
        else:
            text.append(piece, style=color)
    return text
