"""Canonical output representations and Rich style fragment normalization."""

from __future__ import annotations

import re
import threading
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from io import StringIO
from typing import Literal, cast

from pygments.styles.monokai import MonokaiStyle
from rich.cells import cell_len
from rich.console import Console, ConsoleOptions, RenderResult
from rich.markdown import Heading, Markdown
from rich.syntax import PygmentsSyntaxTheme
from rich.text import Text
from rich.theme import Theme as RichTheme

from .palette import PALETTE

OutputFormat = Literal["plain", "rich", "markdown"]
StyleAndText = tuple[str, str]
OutputWriter = Callable[["OutputChunk"], None]

_MD_DEFAULT_WIDTH = 100
_MD_CONSOLE_CACHE_LIMIT = 8
_offscreen_console: Console | None = None
_markdown_consoles: dict[int, Console] = {}
_markdown_lock = threading.Lock()


_PYGMENTS_COLOR_MAP: dict[str, str] = {
    # Monokai foregrounds remapped onto the agent palette. Pygments resolves the most
    # specific token first, so remapping *colors* keeps every token coherent instead
    # of overriding a handful of token classes and leaking the rest.
    "#f8f8f2": PALETTE.fg,
    "#959077": PALETTE.faint,
    "#66d9ef": PALETTE.info,
    "#a6e22e": PALETTE.accent,
    "#e6db74": PALETTE.success,
    "#ae81ff": PALETTE.accent_alt,
    "#ed007e": PALETTE.accent_alt,
    "#ff4689": PALETTE.accent_alt,
    "#1e0010": PALETTE.bg,
}
_HEX_COLOR_RE = re.compile(r"#[0-9a-fA-F]{6}")


def _remap_syntax_colors(spec: str) -> str:
    """Translate every hex color in a Pygments style spec through ``_PYGMENTS_COLOR_MAP``."""
    return _HEX_COLOR_RE.sub(
        lambda match: _PYGMENTS_COLOR_MAP.get(match.group(0).lower(), match.group(0)),
        str(spec),
    )


class _AgentSyntaxStyle(MonokaiStyle):
    """Pygments style: Monokai's token coverage repainted with the agent palette."""

    background_color = PALETTE.panel
    styles = {token: _remap_syntax_colors(spec) for token, spec in MonokaiStyle.styles.items()}


SYNTAX_THEME = PygmentsSyntaxTheme(_AgentSyntaxStyle)

_MARKDOWN_THEME = RichTheme(
    {
        "markdown.h1": f"bold {PALETTE.accent}",
        "markdown.h1.border": PALETTE.line_strong,
        "markdown.h2": f"bold {PALETTE.accent}",
        "markdown.h3": f"bold {PALETTE.accent_alt}",
        "markdown.h4": f"bold {PALETTE.fg}",
        "markdown.code": f"bold {PALETTE.accent} on {PALETTE.panel}",
        "markdown.code_block": f"{PALETTE.fg} on {PALETTE.panel}",
        "markdown.block_quote": f"italic {PALETTE.muted}",
        "markdown.block_quote.border": PALETTE.accent,
        "markdown.item.bullet": f"bold {PALETTE.accent}",
        "markdown.item.number": f"bold {PALETTE.accent}",
        "markdown.hr": PALETTE.line_strong,
        "markdown.link": f"bold {PALETTE.accent}",
        "markdown.link_url": f"underline {PALETTE.info}",
    }
)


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


class _LeftHeading(Heading):
    """Left-aligned Markdown heading without Rich's centered H1 box."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        text = self.text
        text.justify = "left"
        if self.tag == "h1":
            yield Text.assemble(
                ("▍ ", f"bold {PALETTE.accent}"), (text.plain, f"bold underline {PALETTE.accent}")
            )
        elif self.tag == "h2":
            yield Text.assemble(
                ("▎ ", f"bold {PALETTE.accent}"), (text.plain, f"bold {PALETTE.accent}")
            )
        else:
            yield text


class _AgentMarkdown(Markdown):
    """Markdown renderer with left-aligned headings and palette-matched code highlighting."""

    elements = {**Markdown.elements, "heading_open": _LeftHeading}

    def __init__(self, markup: str) -> None:
        # ``Markdown`` annotates ``code_theme`` as ``str`` but hands it straight to
        # ``Syntax``, which accepts a prebuilt ``SyntaxTheme`` instance.
        super().__init__(markup, code_theme=cast(str, SYNTAX_THEME))


def _markdown_console(width: int) -> Console:
    """Return a cached offscreen Console for one wrap width (Markdown layout is stateless)."""
    console = _markdown_consoles.get(width)
    if console is None:
        if len(_markdown_consoles) >= _MD_CONSOLE_CACHE_LIMIT:
            _markdown_consoles.clear()
        console = Console(
            file=StringIO(),
            width=width,
            tab_size=4,
            highlight=False,
            legacy_windows=False,
            theme=_MARKDOWN_THEME,
        )
        _markdown_consoles[width] = console
    return console


def markdown_fragments(text: str, width: int | None = None) -> list[StyleAndText]:
    """Render Markdown text into ``(style, text)`` fragments wrapped at ``width`` columns."""
    wrap_width = width if width is not None and width > 0 else _MD_DEFAULT_WIDTH
    with _markdown_lock:
        console = _markdown_console(wrap_width)
        segments = [
            (_style_to_inline_str(segment.style), segment.text)
            for segment in console.render(_AgentMarkdown(text), console.options)
            if segment.text
        ]

    merged: list[StyleAndText] = []
    for style, piece in segments:
        if merged and merged[-1][0] == style:
            merged[-1] = (style, merged[-1][1] + piece)
        else:
            merged.append((style, piece))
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
