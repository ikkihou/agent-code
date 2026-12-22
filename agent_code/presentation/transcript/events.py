"""Translation of wire events into OutputChunks and tool-call summary labels."""

from __future__ import annotations

import json

from ..diff import diff_line_role, render_diff
from ..output import OutputChunk, Span, render_user_prompt
from ..wire import (
    CommandPreview,
    ContextCompacted,
    DiffPreview,
    Line,
    PromptEcho,
    ToolCallCompleted,
    WireEvent,
)

_TOOL_MARKS: dict[str, str] = {"ok": "✓", "error": "✗", "declined": "⊘", "skipped": "⊘"}
_MAX_FOLD_NAMES = 6

_READ_TOOL_NAMES: frozenset[str] = frozenset({"read_file", "list_files", "glob", "grep"})
_EDIT_TOOL_NAMES: frozenset[str] = frozenset({"file_edit", "file_write"})
_COMMAND_TOOL_NAMES: frozenset[str] = frozenset({"bash"})


def tool_category(name: str) -> str:
    """Classify a tool name into the transcript's display grouping category.

    Returns one of ``"read"``, ``"command"``, ``"edit"``, or ``"other"``. This is
    presentation metadata shared by the interactive views, not execution policy.
    """
    if name in _READ_TOOL_NAMES:
        return "read"
    if name in _COMMAND_TOOL_NAMES:
        return "command"
    if name in _EDIT_TOOL_NAMES:
        return "edit"
    return "other"


_SUMMARY_KEYS: tuple[str, ...] = (
    "command",
    "file_path",
    "path",
    "pattern",
    "query",
    "url",
    "name",
    "title",
    "description",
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


def _extract_arg_value(
    args_preview: str,
    args_full: str,
    keys: tuple[str, ...],
    max_cells: int | None,
) -> str:
    """Extract the first non-empty string argument among ``keys``."""
    for raw in (args_full, args_preview):
        if not raw:
            continue
        try:
            parsed = json.loads(raw)
        except TypeError, ValueError:
            parsed = None
        if isinstance(parsed, dict):
            for key in keys:
                value = parsed.get(key)
                if isinstance(value, str) and value.strip():
                    collapsed = _collapse_whitespace(value)
                    return collapsed if max_cells is None else collapsed[:max_cells]
        elif isinstance(parsed, str) and parsed.strip():
            collapsed = _collapse_whitespace(parsed)
            return collapsed if max_cells is None else collapsed[:max_cells]
    return ""


def _summarize_args(args_preview: str, args_full: str) -> str:
    """Extract the most descriptive primary argument value for a compact tool title."""
    return _extract_arg_value(args_preview, args_full, _SUMMARY_KEYS, _SUMMARY_MAX_CELLS)


def format_tool_call(
    name: str,
    args_preview: str,
    status: str,
    args_full: str = "",
) -> str:
    """Format a single-line collapsible header for a finished tool call.

    Shell commands use a ``$ command`` line; other tools keep a status mark and
    compact ``name · summary`` label (e.g. ``✓ subagent · Inspect notes``).
    """
    suffix = f" ({status})" if status in ("declined", "skipped") else ""
    if name == "bash":
        command = _extract_arg_value(args_preview, args_full, ("command",), None)
        if command:
            return f"$ {command}{suffix}"
    mark = _TOOL_MARKS.get(status, "✓")
    summary = _summarize_args(args_preview, args_full)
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


def event_to_chunks(event: WireEvent) -> list[OutputChunk]:
    """Convert a non-streaming wire event into a list of display OutputChunks."""
    if isinstance(event, Line):
        text = event.text if event.text.endswith("\n") else event.text + "\n"
        return [OutputChunk(text, spans=event.spans)]
    if isinstance(event, PromptEcho):
        return [render_user_prompt(event.text)]
    if isinstance(event, ToolCallCompleted):
        line = format_tool_fold([(event.name, tool_outcome(event))])
        return [OutputChunk(line + "\n")]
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
