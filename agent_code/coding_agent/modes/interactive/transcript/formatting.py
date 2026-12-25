"""Pure Rich formatting helpers for conversation blocks (no Textual dependency)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from rich.text import Text

from agent_code.presentation import (
    ThinkingItem,
    ToolCallItem,
    diff_line_style,
    format_step_title,
    render_diff,
    style,
    tool_category,
)


def duration_label(duration: float) -> str:
    """Format a positive thinking duration as milliseconds under 1s, else seconds."""
    if duration < 1:
        return f"{max(1, round(duration * 1000))}ms"
    return f"{duration:.1f}s"


def format_thinking_title(duration: float) -> str:
    """Format the ThinkingBlock header (e.g. ``Thought: 184ms``)."""
    if duration <= 0:
        return "Thought"
    return f"Thought: {duration_label(duration)}"


def style_exploration_label(read_count: int, failed_count: int = 0) -> Text:
    """Build the compact ``→ Explored: N reads`` row for grouped read tools."""
    text = Text()
    text.append("→ ", style=style("tool.explore.arrow"))
    text.append("Explored: ", style=style("tool.explore.label"))
    noun = "read" if read_count == 1 else "reads"
    text.append(f"{read_count} {noun}", style=style("tool.explore.count"))
    if failed_count:
        text.append(f" · {failed_count} failed", style=style("tool.explore.error"))
    return text


@dataclass
class StepMetrics:
    """Mutable category tallies and status flags for one StepBlock."""

    commands: int = 0
    edits: int = 0
    thoughts: int = 0
    reads: int = 0
    tools: int = 0
    has_error: bool = False
    has_warn: bool = False

    def record(self, item: ThinkingItem | ToolCallItem) -> str:
        """Record ``item`` and return its display category."""
        if isinstance(item, ThinkingItem):
            self.thoughts += 1
            return "thinking"
        if item.status == "error":
            self.has_error = True
        elif item.status in ("declined", "skipped"):
            self.has_warn = True
        category = tool_category(item.name)
        if category == "read":
            self.reads += 1
        elif category == "command":
            self.commands += 1
        elif category == "edit":
            self.edits += 1
        else:
            self.tools += 1
            return "other"
        return category

    def counts(self) -> dict[str, int]:
        """Return keyword counts accepted by ``format_step_title``."""
        return {
            "commands": self.commands,
            "edits": self.edits,
            "thoughts": self.thoughts,
            "reads": self.reads,
            "tools": self.tools,
        }

    def title(self) -> str:
        """Return the plain-text summary title for the step."""
        return format_step_title(**self.counts())


def _append_dict_args(detail: Text, parsed: dict[object, object]) -> None:
    """Append syntax-highlighted ``key: value`` lines for a tool argument dictionary."""
    for index, (raw_key, value) in enumerate(parsed.items()):
        if index:
            detail.append("\n")
        detail.append(f"{raw_key}", style=style("detail.key"))
        detail.append(": ", style=style("detail.sep"))
        if isinstance(value, str):
            if "\n" in value:
                detail.append("\n")
                for line_idx, line in enumerate(value.splitlines()):
                    if line_idx:
                        detail.append("\n")
                    detail.append(f"  {line}", style=style("detail.value"))
            else:
                detail.append(value, style=style("detail.value"))
        else:
            detail.append(json.dumps(value, ensure_ascii=False), style=style("detail.value.alt"))


def _parse_tool_args(item: ToolCallItem) -> object:
    """Parse a tool call's full (or preview) JSON arguments, returning None on failure."""
    raw_args = item.args_full or item.args_preview
    if not raw_args:
        return None
    try:
        return json.loads(raw_args)
    except TypeError, ValueError:
        return None


def format_tool_detail(item: ToolCallItem) -> Text:
    """Format expanded tool-call body content without repeating the header line."""
    detail = Text()
    parsed = _parse_tool_args(item)
    result_style = style("result.error") if item.status == "error" else style("result")

    if item.name == "bash":
        result = item.result.rstrip("\n")
        if result:
            detail.append(result, style=result_style)
        return detail

    if (
        item.name == "file_edit"
        and isinstance(parsed, dict)
        and isinstance(parsed.get("old_string"), str)
        and isinstance(parsed.get("new_string"), str)
    ):
        path = str(parsed.get("file_path") or "file")
        diff_text = render_diff(parsed["old_string"], parsed["new_string"], path, markup=False)
        detail.append("diff ", style=style("detail.diff.label"))
        detail.append(f"{path}\n", style=style("detail.path"))
        for line in diff_text.splitlines():
            detail.append(line + "\n", style=diff_line_style(line))
    elif isinstance(parsed, dict) and parsed:
        _append_dict_args(detail, parsed)
    else:
        detail.append("args: ", style=style("detail.args.label"))
        detail.append(
            item.args_full or item.args_preview or "(none)",
            style=style("detail.args.empty"),
        )

    if item.result:
        if len(detail):
            if not detail.plain.endswith("\n"):
                detail.append("\n")
            detail.append("\n")
        detail.append(item.result.rstrip("\n"), style=result_style)
    return detail
