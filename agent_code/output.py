"""Canonical output representations and Rich style fragment normalization."""

from __future__ import annotations

from collections.abc import Callable, Iterable
from dataclasses import dataclass
from io import StringIO
from typing import Literal

from rich.cells import cell_len
from rich.console import Console
from rich.markdown import Markdown

OutputFormat = Literal["plain", "rich", "markdown"]
StyleAndText = tuple[str, str]
OutputWriter = Callable[["OutputChunk"], None]

_MD_DEFAULT_WIDTH = 100
_offscreen_console: Console | None = None


@dataclass(frozen=True)
class OutputChunk:
    """Static text unit with optional Rich style fragments and full-width padding intent."""

    text: str
    format: OutputFormat = "plain"
    fragments: tuple[StyleAndText, ...] = ()
    full_width: bool = False


@dataclass(frozen=True)
class ThinkingItem:
    """Contiguous extended-thinking block with elapsed duration in seconds."""

    text: str
    duration: float = 0.0


@dataclass(frozen=True)
class ToolCallItem:
    """Finished tool call record for collapsible transcript rendering."""

    name: str
    args_preview: str
    status: str  # "ok" | "error" | "declined" | "skipped"
    args_full: str = ""
    result: str = ""


TranscriptItem = OutputChunk | ThinkingItem | ToolCallItem


def _get_offscreen_console() -> Console:
    """Return a shared wide offscreen Console for parsing Rich markup without wrapping."""
    global _offscreen_console
    if _offscreen_console is None:
        _offscreen_console = Console(
            file=StringIO(),
            force_terminal=True,
            color_system="truecolor",
            width=4096,
        )
    return _offscreen_console


def _style_to_inline_str(style: object) -> str:
    """Convert a Rich Style object into an inline style string."""
    if style is None:
        return ""
    text = str(style)
    return "" if text == "none" else text


def rich_markup_fragments(markup_text: str) -> list[StyleAndText]:
    """Parse Rich markup text into ``(style, text)`` fragments."""
    console = _get_offscreen_console()
    text = console.render_str(markup_text, markup=True, highlight=False)
    return [
        (_style_to_inline_str(segment.style), segment.text)
        for segment in console.render(text, console.options)
        if segment.text
    ]


def markdown_fragments(text: str, width: int | None = None) -> list[StyleAndText]:
    """Render Markdown text into ``(style, text)`` fragments wrapped at ``width`` columns."""
    wrap_width = width if width is not None and width > 0 else _MD_DEFAULT_WIDTH
    console = Console(
        file=StringIO(),
        width=wrap_width,
        tab_size=4,
        highlight=False,
        legacy_windows=False,
    )
    merged: list[StyleAndText] = []
    for segment in console.render(Markdown(text), console.options):
        if not segment.text:
            continue
        style = _style_to_inline_str(segment.style)
        if merged and merged[-1][0] == style:
            merged[-1] = (style, merged[-1][1] + segment.text)
        else:
            merged.append((style, segment.text))
    return merged


def chunk_fragments(chunk: OutputChunk, width: int | None = None) -> list[StyleAndText]:
    """Normalize an OutputChunk into ``(style, text)`` fragments."""
    if chunk.fragments:
        return list(chunk.fragments)
    if chunk.format == "rich":
        return rich_markup_fragments(chunk.text)
    if chunk.format == "markdown":
        return markdown_fragments(chunk.text, width=width)
    if chunk.text:
        return [("", chunk.text)]
    return []


def pad_full_width(fragments: Iterable[StyleAndText], columns: int) -> list[StyleAndText]:
    """Pad each visual line in ``fragments`` to ``columns`` terminal display cells."""
    if columns <= 0:
        return list(fragments)

    padded: list[StyleAndText] = []
    line_width = 0
    line_has_text = False
    line_style = ""

    def append_fragment(style: str, text: str) -> None:
        if not text:
            return
        if padded and padded[-1][0] == style:
            padded[-1] = (style, padded[-1][1] + text)
        else:
            padded.append((style, text))

    for style, text in fragments:
        text = text.expandtabs(8)
        start = 0
        for index, char in enumerate(text):
            if char != "\n":
                continue
            segment = text[start:index]
            if segment:
                append_fragment(style, segment)
                line_width += cell_len(segment)
                line_has_text = True
                if style:
                    line_style = style
            if line_has_text and line_style and line_width < columns:
                append_fragment(line_style, " " * (columns - line_width))
            append_fragment(style, "\n")
            line_width = 0
            line_has_text = False
            line_style = ""
            start = index + 1

        tail = text[start:]
        if tail:
            append_fragment(style, tail)
            line_width += cell_len(tail)
            line_has_text = True
            if style:
                line_style = style

    if line_has_text and line_style and line_width < columns:
        append_fragment(line_style, " " * (columns - line_width))
    return padded
