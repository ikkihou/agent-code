"""Terminal-cell width measurement, text clipping, and path shortening helpers."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

from rich.cells import cell_len
from rich.text import Text

from ...output import StyleAndText


def fit_width(text: str, columns: int) -> str:
    """Truncate ``text`` to at most ``columns`` terminal display cells without an ellipsis."""
    if columns <= 0:
        return ""
    if cell_len(text) <= columns:
        return text
    kept: list[str] = []
    used = 0
    for char in text:
        width = cell_len(char)
        if used + width > columns:
            break
        kept.append(char)
        used += width
    return "".join(kept)


def clip_text(text: str, width: int) -> str:
    """Truncate ``text`` to at most ``width`` display cells, appending an ellipsis on overflow."""
    if width <= 0:
        return ""
    if cell_len(text) <= width:
        return text
    piece = Text(text)
    piece.truncate(width, overflow="ellipsis")
    return piece.plain


def clip_fragments(parts: Sequence[StyleAndText], width: int) -> list[StyleAndText]:
    """Clip a sequence of styled text fragments to ``width`` display cells."""
    if width <= 0:
        return []
    kept: list[StyleAndText] = []
    used = 0
    for style, text in parts:
        room = width - used
        if room <= 0:
            break
        piece_width = cell_len(text)
        if piece_width <= room:
            kept.append((style, text))
            used += piece_width
            continue
        kept.append((style, clip_text(text, room)))
        break
    return kept


def visible_width(parts: Sequence[StyleAndText]) -> int:
    """Return total display cell width of a styled fragment sequence."""
    return sum(cell_len(text) for _, text in parts)


def middle_truncate(text: str, max_cells: int) -> str:
    """Shorten a path string to ``max_cells`` by eliding middle components (``a/…/b``)."""
    if max_cells <= 0:
        return ""
    if cell_len(text) <= max_cells:
        return text
    sep = "\\" if "\\" in text and "/" not in text else "/"
    parts = [part for part in text.split(sep) if part]
    if len(parts) <= 2:
        return clip_text(text, max_cells)
    head, tail = parts[0], parts[-1]
    candidate = f"{head}{sep}…{sep}{tail}"
    if cell_len(candidate) <= max_cells:
        return candidate
    room = max_cells - cell_len(tail) - 2
    if room >= 2:
        return f"{clip_text(head, room)}{sep}…{sep}{tail}"
    return clip_text(tail, max_cells)


def split_path(text: str) -> tuple[str, str]:
    """Split ``text`` into a directory prefix (including separator) and leaf name."""
    cut = max(text.rfind("/"), text.rfind("\\"))
    if cut < 0:
        return "", text
    return text[: cut + 1], text[cut + 1 :]


def display_path(path: Path) -> str:
    """Format ``path`` with the user's home directory replaced by ``~``."""
    try:
        home = Path.home().resolve()
        rel = path.resolve().relative_to(home)
    except OSError, RuntimeError, ValueError:
        return str(path)
    text = rel.as_posix()
    return "~" if text == "." else f"~/{text}"
