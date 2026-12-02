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
    "seg.branch.dirty": PALETTE.warning,
    "seg.branch": PALETTE.success,
    "seg.project": f"bold {PALETTE.accent}",
    "seg.cwd": PALETTE.faint,
    "seg.model": PALETTE.accent_alt,
    "seg.provider": PALETTE.muted,
    "seg.ctx": PALETTE.info,
    "ctx.hot": PALETTE.warning,
    "ctx.critical": PALETTE.error,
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
    return PREVIEW_STYLE


def render_live(live: LiveArea, columns: int, now: float) -> Text:
    """Render the uncommitted LiveArea state into a Rich ``Text`` object."""
    text = Text()
    for style, piece in live.formatted(columns, now):
        if "spinner" in style:
            text.append(piece, style=SPINNER_STYLE)
        elif "preview" in style:
            text.append(piece, style=diff_line_style(piece))
        elif "steer" in style:
            text.append(piece, style=f"bold {PALETTE.accent_alt}")
        elif "queued" in style:
            text.append(piece, style=PALETTE.muted)
        else:
            text.append(piece)
    return text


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
        for token, token_color in _STATUS_COLORS.items():
            if token in style:
                color = token_color
                break
        text.append(piece, style=color)
    return text
