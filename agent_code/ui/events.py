"""Translation of wire events into OutputChunks and tool-call summary labels."""

from __future__ import annotations

import json

from ..approval import render_diff
from ..output import OutputChunk, Span
from ..wire import (
    CommandPreview,
    ContextCompacted,
    DiffPreview,
    Line,
    PromptEcho,
    ToolCallCompleted,
    WireEvent,
)
from .render import diff_line_role

_TOOL_MARKS: dict[str, str] = {"ok": "✓", "error": "✗", "declined": "⊘", "skipped": "⊘"}
_MAX_FOLD_NAMES = 6

_SUMMARY_KEYS: tuple[str, ...] = (
    "command",
    "file_path",
    "path",
    "pattern",
    "query",
    "url",
    "name",
    "title",
    "prompt",
)
_SUMMARY_MAX_CELLS = 48


def tool_outcome(event: ToolCallCompleted) -> str:
    """Map a ToolCallCompleted event to its status token (``ok``, ``error``, ``declined``, ``skipped``)."""
    if event.outcome in ("declined", "skipped"):
        return event.outcome
    return "error" if event.is_error else "ok"


def _collapse_whitespace(text: str) -> str:
    """Collapse consecutive whitespace in ``text`` to a single space."""
    return " ".join(text.split())


def _summarize_args(args_preview: str, args_full: str) -> str:
    """Extract the most descriptive primary argument value for a compact tool title."""
    for raw in (args_full, args_preview):
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except TypeError, ValueError:
            parsed = None
        if isinstance(parsed, dict):
            for key in _SUMMARY_KEYS:
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    return _collapse_whitespace(value)[:_SUMMARY_MAX_CELLS]
        elif isinstance(parsed, str) and parsed.strip():
            return _collapse_whitespace(parsed)[:_SUMMARY_MAX_CELLS]
    return ""


def format_tool_call(
    name: str,
    args_preview: str,
    status: str,
    args_full: str = "",
) -> str:
    """Format a single-line collapsible header for a finished tool call (e.g. ``✓ bash · rg foo``)."""
    mark = _TOOL_MARKS.get(status, "✓")
    summary = _summarize_args(args_preview, args_full)
    suffix = f" ({status})" if status in ("declined", "skipped") else ""
    detail = f" · {summary}" if summary else ""
    return f"{mark} {name}{detail}{suffix}"


def format_tool_fold(items: list[tuple[str, str]]) -> str:
    """Format a compact summary line for a burst of ``(tool_name, status)`` pairs."""
    if not items:
        return ""

    if len(items) == 1:
        name, status = items[0]
        mark = _TOOL_MARKS.get(status, "✓")
        suffix = "" if status == "ok" else f" ({status})"
        return f"{mark} {name}{suffix}"

    counts: dict[tuple[str, str], int] = {}
    order: list[tuple[str, str]] = []
    for key in items:
        if key not in counts:
            counts[key] = 0
            order.append(key)
        counts[key] += 1

    parts: list[str] = []
    for key in order[:_MAX_FOLD_NAMES]:
        name, status = key
        part = f"{name} ×{counts[key]}" if counts[key] > 1 else name
        if status != "ok":
            part += f" ({status})"
        parts.append(part)
    if len(order) > _MAX_FOLD_NAMES:
        parts.append("…")

    mark = "✗" if any(status != "ok" for _, status in items) else "✓"
    return f"{mark} {len(items)} tools: " + ", ".join(parts)


def tool_fold_chunk(items: list[tuple[str, str]]) -> OutputChunk | None:
    """Wrap ``format_tool_fold(items)`` in an OutputChunk, or return None when empty."""
    line = format_tool_fold(items)
    return OutputChunk(line + "\n") if line else None


def event_to_chunks(event: WireEvent) -> list[OutputChunk]:
    """Convert a non-streaming wire event into a list of display OutputChunks."""
    if isinstance(event, Line):
        return [OutputChunk(event.text + "\n")]
    if isinstance(event, PromptEcho):
        return [render_user_prompt(event.text)]
    if isinstance(event, ToolCallCompleted):
        chunk = tool_fold_chunk([(event.name, tool_outcome(event))])
        return [chunk] if chunk is not None else []
    if isinstance(event, DiffPreview):
        header = f"\nDiff for {event.path}:"
        header_spans = (
            Span("\n"),
            Span("Diff for ", "diff.meta"),
            Span(event.path, "detail.path"),
            Span(":", "diff.meta"),
        )
        diff_text = render_diff(event.old, event.new, event.path, markup=False)
        diff_spans = tuple(
            Span(line + "\n", diff_line_role(line)) for line in diff_text.splitlines()
        )
        return [
            OutputChunk(header, spans=header_spans),
            OutputChunk(diff_text + "\n", spans=diff_spans),
        ]
    if isinstance(event, CommandPreview):
        text = f"\nCommand: {event.command}\n"
        spans = (
            Span("\n"),
            Span("Command: ", "diff.meta"),
            Span(event.command, "detail.command"),
            Span("\n"),
        )
        return [OutputChunk(text, spans=spans)]
    if isinstance(event, ContextCompacted):
        description = event.describe()
        return [
            OutputChunk(
                description + "\n",
                spans=(Span(description, "muted"), Span("\n")),
            )
        ]
    return []


def render_user_prompt(text: str) -> OutputChunk:
    """Format a user prompt as a full-width highlighted OutputChunk.

    A blank echo-styled row pads the block above and below so the prompt reads as a
    distinct card against agent output, which never carries a background.
    """
    normalized = text.rstrip()
    if not normalized.strip():
        return OutputChunk("")
    lines = normalized.splitlines()

    # (plain text, spans covering that text) per visual row, including the two pad rows.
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
