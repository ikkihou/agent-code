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

from .theme import THEME, style

OutputFormat = Literal["plain", "markdown"]
StyleAndText = tuple[str, str]
OutputWriter = Callable[["OutputChunk"], None]

_MD_DEFAULT_WIDTH = 100
_MD_CONSOLE_CACHE_LIMIT = 8
_markdown_consoles: dict[int, Console] = {}
_markdown_lock = threading.Lock()


_PYGMENTS_COLOR_MAP: dict[str, str] = {
    # Monokai foregrounds remapped onto the agent palette. Pygments resolves the most
    # specific token first, so remapping *colors* keeps every token coherent instead
    # of overriding a handful of token classes and leaking the rest.
    "#f8f8f2": THEME.palette.fg,
    "#959077": THEME.palette.faint,
    "#66d9ef": THEME.palette.info,
    "#a6e22e": THEME.palette.accent,
    "#e6db74": THEME.palette.success,
    "#ae81ff": THEME.palette.accent_alt,
    "#ed007e": THEME.palette.accent_alt,
    "#ff4689": THEME.palette.accent_alt,
    "#1e0010": THEME.palette.bg,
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

    background_color = THEME.palette.panel
    styles = {token: _remap_syntax_colors(spec) for token, spec in MonokaiStyle.styles.items()}


SYNTAX_THEME = PygmentsSyntaxTheme(_AgentSyntaxStyle)

_MARKDOWN_THEME = RichTheme(
    {
        "markdown.h1": style("md.h1"),
        "markdown.h1.border": style("md.h1.border"),
        "markdown.h2": style("md.h2"),
        "markdown.h3": style("md.h3"),
        "markdown.h4": style("md.h4"),
        "markdown.code": style("md.code"),
        "markdown.code_block": style("md.code_block"),
        "markdown.block_quote": style("md.quote"),
        "markdown.block_quote.border": style("md.quote.border"),
        "markdown.item.bullet": style("md.bullet"),
        "markdown.item.number": style("md.number"),
        "markdown.hr": style("md.hr"),
        "markdown.link": style("md.link"),
        "markdown.link_url": style("md.link_url"),
    }
)


@dataclass(frozen=True)
class Span:
    """One piece of text tagged with a semantic style role (never a concrete style)."""

    text: str
    role: str = ""


@dataclass(frozen=True)
class OutputChunk:
    """Static text unit carrying semantic spans, a content type, and layout intent.

    Each span names a role that the frontend resolves through
    :func:`agent_code.theme.style`; ``text`` stays ANSI-free for transcripts and other
    plain consumers.
    """

    text: str
    format: OutputFormat = "plain"
    full_width: bool = False
    spans: tuple[Span, ...] = ()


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


def _style_to_inline_str(style: object) -> str:
    """Convert a Rich Style object into an inline style string."""
    if style is None:
        return ""
    text = str(style)
    return "" if text == "none" else text


class _LeftHeading(Heading):
    """Left-aligned Markdown heading without Rich's centered H1 box."""

    def __rich_console__(self, console: Console, options: ConsoleOptions) -> RenderResult:
        text = self.text
        text.justify = "left"
        if self.tag == "h1":
            yield Text.assemble(
                ("▍ ", style("md.heading.marker")), (text.plain, style("md.heading.h1"))
            )
        elif self.tag == "h2":
            yield Text.assemble(
                ("▎ ", style("md.heading.marker")), (text.plain, style("md.heading.h2"))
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


def _is_blank_line(line: list[StyleAndText]) -> bool:
    """Return True when every fragment in a visual line is whitespace."""
    return not any(piece.strip() for _, piece in line)


def _split_fragment_lines(fragments: list[StyleAndText]) -> list[list[StyleAndText]]:
    """Split styled fragments into visual lines, preserving the style of each piece."""
    lines: list[list[StyleAndText]] = [[]]
    for frag_style, text in fragments:
        for index, part in enumerate(text.split("\n")):
            if index:
                lines.append([])
            if part:
                lines[-1].append((frag_style, part))
    return lines


def _trim_block_padding(fragments: list[StyleAndText]) -> list[StyleAndText]:
    """Remove the blank lines Rich Markdown wraps around standalone block constructs.

    Every ``OutputChunk`` is rendered as its own Markdown document, so the blank line
    Rich inserts before a fenced code block, list, quote, or table duplicates the blank
    row the previous block already ends with; fenced code and tables also keep trailing
    padding rows. Trimming both ends to the block's content plus one trailing newline
    keeps stacked blocks separated by exactly one blank line.
    """
    lines = _split_fragment_lines(fragments)
    while lines and _is_blank_line(lines[0]):
        lines.pop(0)
    while lines and _is_blank_line(lines[-1]):
        lines.pop()
    trimmed: list[StyleAndText] = []
    for line in lines:
        trimmed.extend(line)
        trimmed.append(("", "\n"))
    return trimmed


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

    segments = _trim_block_padding(segments)
    merged: list[StyleAndText] = []
    for frag_style, piece in segments:
        if merged and merged[-1][0] == frag_style:
            merged[-1] = (frag_style, merged[-1][1] + piece)
        else:
            merged.append((frag_style, piece))
    return merged


def chunk_fragments(chunk: OutputChunk, width: int | None = None) -> list[StyleAndText]:
    """Normalize an OutputChunk into ``(style, text)`` fragments."""
    if chunk.spans:
        return [(style(span.role) if span.role else "", span.text) for span in chunk.spans]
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

    def append_fragment(frag_style: str, text: str) -> None:
        if not text:
            return
        if padded and padded[-1][0] == frag_style:
            padded[-1] = (frag_style, padded[-1][1] + text)
        else:
            padded.append((frag_style, text))

    for frag_style, text in fragments:
        text = text.expandtabs(8)
        start = 0
        for index, char in enumerate(text):
            if char != "\n":
                continue
            segment = text[start:index]
            if segment:
                append_fragment(frag_style, segment)
                line_width += cell_len(segment)
                line_has_text = True
                if frag_style:
                    line_style = frag_style
            if line_has_text and line_style and line_width < columns:
                append_fragment(line_style, " " * (columns - line_width))
            append_fragment(frag_style, "\n")
            line_width = 0
            line_has_text = False
            line_style = ""
            start = index + 1

        tail = text[start:]
        if tail:
            append_fragment(frag_style, tail)
            line_width += cell_len(tail)
            line_has_text = True
            if frag_style:
                line_style = frag_style

    if line_has_text and line_style and line_width < columns:
        append_fragment(line_style, " " * (columns - line_width))
    return padded


def chunk_to_text(chunk: OutputChunk, width: int | None = None) -> Text:
    """Convert an OutputChunk into a Rich ``Text`` object wrapped/padded to ``width``."""
    fragments = chunk_fragments(chunk, width=width)
    if chunk.full_width and width is not None:
        fragments = pad_full_width(fragments, width)
    text = Text()
    for frag_style, piece in fragments:
        text.append(piece, style=frag_style)
    return text


def render_user_prompt(text: str) -> OutputChunk:
    """Format a user prompt as a full-width highlighted OutputChunk.

    A blank echo-styled row pads the block above and below so the prompt reads as a
    distinct card against agent output, which never carries a background.
    """
    normalized = text.rstrip()
    if not normalized.strip():
        return OutputChunk("")
    lines = normalized.splitlines()

    rows: list[tuple[str, tuple[Span, ...]]] = [(" ", (Span(" ", "prompt.echo"),))]
    for index, line in enumerate(lines):
        if index == 0:
            rows.append(
                (
                    f" ❯ {line}",
                    (Span(" ❯ ", "prompt.echo.mark"), Span(line, "prompt.echo")),
                )
            )
        else:
            continuation = f"   {line}"
            rows.append((continuation, (Span(continuation, "prompt.echo"),)))
    rows.append((" ", (Span(" ", "prompt.echo"),)))

    spans: list[Span] = []
    for index, (_, row_spans) in enumerate(rows):
        if index:
            spans.append(Span("\n"))
        spans.extend(row_spans)
    spans.append(Span("\n"))
    body = "\n".join(row for row, _ in rows) + "\n"
    return OutputChunk(body, spans=tuple(spans), full_width=True)
