"""Rich ``Text`` renderers for OutputChunks, LiveArea, and the bottom status bar."""

from __future__ import annotations

from pathlib import Path

from rich.text import Text

from ..output import OutputChunk, StyleAndText, chunk_fragments, pad_full_width
from ..runtime import RuntimeState
from .gitinfo import GitInfo
from .live import LiveArea
from .status import bottom_toolbar
from .theme import PALETTE

SPINNER_STYLE = f"bold {PALETTE.accent}"
PREVIEW_STYLE = PALETTE.warning

_STATUS_COLORS: dict[str, str] = {
    "mode.default": f"bold {PALETTE.on_accent} on {PALETTE.accent}",
    "mode.edits": f"bold {PALETTE.on_accent} on {PALETTE.success}",
    "mode.plan": f"bold {PALETTE.on_accent} on {PALETTE.warning}",
    "mode.full": f"bold {PALETTE.on_accent} on {PALETTE.error}",
    "seg.branch.dirty": f"bold {PALETTE.warning}",
    "seg.branch": PALETTE.success,
    "seg.project": f"bold {PALETTE.accent}",
    "seg.cwd": PALETTE.muted,
    "seg.model": f"bold {PALETTE.accent_alt}",
    "seg.provider": PALETTE.muted,
    "seg.sep": PALETTE.faint,
    "seg.ctx": PALETTE.info,
    "ctx.hot": f"bold {PALETTE.warning}",
    "ctx.critical": f"bold {PALETTE.error}",
}
_STATUS_FG = PALETTE.fg


def chunk_to_text(chunk: OutputChunk, width: int | None = None) -> Text:
    """Convert an OutputChunk into a Rich ``Text`` object wrapped/padded to ``width``."""
    fragments = chunk_fragments(chunk, width=width)
    if chunk.full_width and width is not None:
        fragments = pad_full_width(fragments, width)
    text = Text()
    for style, piece in fragments:
        text.append(piece, style=style)
    return text


def diff_line_style(line: str) -> str:
    """Return the Rich inline style for a unified diff or preview line."""
    if line.startswith("---") or line.startswith("+++"):
        return f"bold {PALETTE.fg}"
    if line.startswith("+"):
        return PALETTE.success
    if line.startswith("-"):
        return PALETTE.error
    if line.startswith("@@"):
        return PALETTE.accent
    if line.startswith("⏸"):
        return f"bold {PALETTE.warning}"
    if line.startswith(("╭", "│", "╰")):
        return PALETTE.info
    return PREVIEW_STYLE


def _append_spinner_line(text: Text, piece: str) -> None:
    """Append a multi-toned spinner line (activity, elapsed time, and interrupt hint)."""
    if " · " not in piece:
        text.append(piece, style=SPINNER_STYLE)
        return
    head, rest = piece.split(" · ", 1)
    text.append(head, style=SPINNER_STYLE)
    text.append(" · ", style=PALETTE.faint)
    if "  " in rest:
        elapsed, hint = rest.split("  ", 1)
        text.append(elapsed, style=PALETTE.muted)
        text.append(f"  {hint}", style=PALETTE.faint)
    else:
        text.append(rest, style=PALETTE.muted)


def render_live(live: LiveArea, columns: int, now: float) -> Text:
    """Render the uncommitted LiveArea state into a Rich ``Text`` object."""
    text = Text()
    for style, piece in live.formatted(columns, now):
        if "spinner" in style:
            _append_spinner_line(text, piece)
        elif "preview" in style:
            text.append(piece, style=diff_line_style(piece))
        elif "steer" in style:
            text.append(piece, style=f"bold {PALETTE.accent_alt}")
        elif "queued" in style:
            text.append(piece, style=PALETTE.muted)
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
    text.append("[", style=PALETTE.faint)
    inside = piece[open_idx + 1 : close_idx]
    filled = inside.count("#")
    empty = len(inside) - filled
    if filled > 0:
        text.append("#" * filled, style=f"bold {base_color}")
    if empty > 0:
        text.append("-" * empty, style=PALETTE.faint)
    text.append("]", style=PALETTE.faint)
    tail = piece[close_idx + 1 :]
    paren_idx = tail.find("(")
    if paren_idx >= 0:
        text.append(tail[:paren_idx], style=f"bold {base_color}")
        text.append(tail[paren_idx:], style=PALETTE.muted)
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
    for style, piece in bottom_toolbar(state, cwd=cwd, git=git, width=width):
        color = _STATUS_FG
        is_ctx = False
        for token, token_color in _STATUS_COLORS.items():
            if token in style:
                color = token_color
                is_ctx = token in ("seg.ctx", "ctx.hot", "ctx.critical")
                break
        if is_ctx:
            _append_context_segment(text, piece, color.removeprefix("bold "))
        else:
            text.append(piece, style=color)
    return text
