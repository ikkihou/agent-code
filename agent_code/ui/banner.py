"""Startup header rendering with ASCII mascot, project path, and keybind hints."""

from __future__ import annotations

import shutil
from pathlib import Path

from rich.cells import cell_len

from .. import __version__
from ..output import OutputChunk, StyleAndText
from .textfit import clip_fragments, display_path, middle_truncate
from .theme import PALETTE

_BAO: tuple[str, ...] = (
    "  ╭─^─╮ ",
    " ╭┤• •├╮",
    " ╰┴───┴╯",
)

_BAO_GRADIENT: tuple[str, ...] = (
    f"bold {PALETTE.accent}",
    f"bold {PALETTE.info}",
    f"bold {PALETTE.accent_alt}",
)

_STYLE_ACCENT = f"bold {PALETTE.accent}"
_STYLE_PROJECT = f"bold {PALETTE.accent}"
_STYLE_MODEL = f"bold {PALETTE.accent_alt}"
_STYLE_LABEL = PALETTE.muted
_STYLE_VALUE = PALETTE.fg
_STYLE_HINT_KEY = f"bold {PALETTE.warning}"
_STYLE_HINT = PALETTE.muted
_STYLE_NOISE = PALETTE.faint
_SEP = " │ "
_SEP_WIDTH = 3


def _terminal_columns() -> int:
    """Return the current terminal column count (defaulting to 80)."""
    return shutil.get_terminal_size((80, 24)).columns


def build_banner(
    cwd: Path,
    provider: str,
    model: str,
    base_url: str | None,
    *,
    gutter: int = 0,
) -> OutputChunk:
    """Build the startup banner OutputChunk clipped to fit the current terminal width."""
    columns = _terminal_columns()
    logo_width = max(cell_len(line) for line in _BAO)
    content_width = max(1, columns - 2 * gutter - logo_width - _SEP_WIDTH)

    path = middle_truncate(display_path(cwd), max(8, content_width))
    cut = max(path.rfind("/"), path.rfind("\\"))
    path_fragments: list[StyleAndText] = (
        [(_STYLE_PROJECT, path)]
        if cut < 0
        else [(_STYLE_LABEL, path[: cut + 1]), (_STYLE_PROJECT, path[cut + 1 :])]
    )
    head: list[StyleAndText] = [
        (_STYLE_ACCENT, "agent-code"),
        (_STYLE_NOISE, " "),
        (_STYLE_NOISE, f"v{__version__}"),
        (_STYLE_NOISE, "  ·  "),
        (_STYLE_LABEL, provider),
        (_STYLE_NOISE, "/"),
        (_STYLE_MODEL, model),
    ]
    hints: list[StyleAndText] = [
        (_STYLE_HINT_KEY, "/help"),
        (_STYLE_HINT, " commands"),
        (_STYLE_NOISE, " · "),
        (_STYLE_HINT_KEY, "/model"),
        (_STYLE_HINT, " switch"),
        (_STYLE_NOISE, " · "),
        (_STYLE_HINT_KEY, "/exit"),
        (_STYLE_HINT, " quit"),
        (_STYLE_NOISE, " · "),
        (_STYLE_HINT_KEY, "shift+tab"),
        (_STYLE_HINT, " mode"),
    ]

    rows: list[list[StyleAndText]] = [head, path_fragments, hints]
    if base_url:
        rows.append([(_STYLE_LABEL, "base_url "), (_STYLE_VALUE, base_url)])

    fragments: list[StyleAndText] = []
    for index, row in enumerate(rows):
        if index < len(_BAO):
            style = _BAO_GRADIENT[index % len(_BAO_GRADIENT)]
            fragments.append((style, _BAO[index]))
            fragments.append((_STYLE_NOISE, _SEP))
        else:
            fragments.append(("", " " * logo_width))
            fragments.append((_STYLE_NOISE, _SEP))
        fragments.extend(clip_fragments(row, content_width))
        fragments.append(("", "\n"))
    fragments.append(("", "\n"))

    text = "".join(piece for _, piece in fragments)
    return OutputChunk(text=text, fragments=tuple(fragments))
