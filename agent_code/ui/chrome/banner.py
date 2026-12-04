"""Startup header rendering with ASCII mascot, project path, and keybind hints."""

from __future__ import annotations

import shutil
from pathlib import Path

from rich.cells import cell_len

from ... import __version__
from ...output import OutputChunk, Span, StyleAndText
from .textfit import clip_fragments, display_path, middle_truncate

_BAO: tuple[str, ...] = (
    "  ╭─^─╮ ",
    " ╭┤• •├╮",
    " ╰┴───┴╯",
)

_BAO_GRADIENT: tuple[str, ...] = (
    "banner.logo.0",
    "banner.logo.1",
    "banner.logo.2",
)

_ROLE_ACCENT = "banner.accent"
_ROLE_PROJECT = "banner.project"
_ROLE_MODEL = "banner.model"
_ROLE_LABEL = "banner.label"
_ROLE_VALUE = "banner.value"
_ROLE_HINT_KEY = "banner.hint.key"
_ROLE_HINT = "banner.hint"
_ROLE_NOISE = "banner.noise"
_ROLE_RULE = "banner.rule"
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
        [(_ROLE_PROJECT, path)]
        if cut < 0
        else [(_ROLE_LABEL, path[: cut + 1]), (_ROLE_PROJECT, path[cut + 1 :])]
    )
    head: list[StyleAndText] = [
        (_ROLE_ACCENT, "agent-code"),
        (_ROLE_NOISE, " "),
        (_ROLE_NOISE, f"v{__version__}"),
        (_ROLE_NOISE, "  ·  "),
        (_ROLE_LABEL, provider),
        (_ROLE_NOISE, "/"),
        (_ROLE_MODEL, model),
    ]
    hints: list[StyleAndText] = [
        (_ROLE_HINT_KEY, "/help"),
        (_ROLE_HINT, " commands"),
        (_ROLE_NOISE, " · "),
        (_ROLE_HINT_KEY, "/model"),
        (_ROLE_HINT, " switch"),
        (_ROLE_NOISE, " · "),
        (_ROLE_HINT_KEY, "/exit"),
        (_ROLE_HINT, " quit"),
        (_ROLE_NOISE, " · "),
        (_ROLE_HINT_KEY, "shift+tab"),
        (_ROLE_HINT, " mode"),
    ]

    rows: list[list[StyleAndText]] = [head, path_fragments, hints]
    if base_url:
        rows.append([(_ROLE_LABEL, "base_url "), (_ROLE_VALUE, base_url)])

    fragments: list[StyleAndText] = [("", "\n")]
    for index, row in enumerate(rows):
        if index < len(_BAO):
            role = _BAO_GRADIENT[index % len(_BAO_GRADIENT)]
            fragments.append((role, _BAO[index]))
            fragments.append((_ROLE_NOISE, _SEP))
        else:
            fragments.append(("", " " * logo_width))
            fragments.append((_ROLE_NOISE, _SEP))
        fragments.extend(clip_fragments(row, content_width))
        fragments.append(("", "\n"))
    rule_width = min(max(1, columns - 2 * gutter), 88)
    fragments.append((_ROLE_RULE, "─" * rule_width))
    fragments.append(("", "\n\n"))

    text = "".join(piece for _, piece in fragments)
    spans = tuple(Span(piece, role) for role, piece in fragments)
    return OutputChunk(text=text, spans=spans)
