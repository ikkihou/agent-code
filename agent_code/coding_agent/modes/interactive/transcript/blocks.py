"""Conversation block widgets and detail formatting: TextBlock, ThinkingBlock, ToolCallBlock, StepBlock."""

from __future__ import annotations

import json

from rich.text import Text
from textual.app import ComposeResult
from textual.content import Content
from textual.selection import Selection
from textual.widget import Widget
from textual.widgets import Collapsible, Static
from textual.widgets._collapsible import CollapsibleTitle

from .....presentation import (
    OutputChunk,
    ThinkingItem,
    ToolCallItem,
    chunk_to_text,
    diff_line_style,
    format_step_title,
    format_tool_call,
    render_diff,
    style,
)

_READ_TOOLS = frozenset({"read_file", "list_files", "glob", "grep"})
_EDIT_TOOLS = frozenset({"file_edit", "file_write"})
_COMMAND_TOOLS = frozenset({"bash"})


def _duration_label(duration: float) -> str:
    """Format a positive thinking duration as milliseconds under 1s, else seconds."""
    if duration < 1:
        return f"{max(1, round(duration * 1000))}ms"
    return f"{duration:.1f}s"


def _format_thinking_title(duration: float) -> str:
    """Format the ThinkingBlock header (e.g. ``Thought: 184ms``)."""
    if duration <= 0:
        return "Thought"
    return f"Thought: {_duration_label(duration)}"


def _extract_logical_selection(selection: Selection, text: str) -> str | None:
    """Extract selected text from logical lines with bounds clamping.

    Textual reports selection offsets against logical lines (wrapped visual rows
    share the logical line's ``y``), so slice the rendered plain text rather than
    per-row render lines. Trailing padding is trimmed and a trailing newline from
    the widget content is omitted so adjacent widgets join with a single newline.
    """
    if not text:
        return None
    lines = [line.rstrip() for line in text.split("\n")]
    if not lines:
        return None

    start = selection.start
    end = selection.end
    sy, sx = (start.y, start.x) if start is not None else (0, 0)
    ey, ex = (len(lines) - 1, len(lines[-1])) if end is None else (end.y, end.x)

    if (ey, ex) < (sy, sx):
        sy, sx, ey, ex = ey, ex, sy, sx
    if sy >= len(lines):
        return None
    sy = max(0, sy)
    ey = min(len(lines) - 1, max(0, ey))
    sx = max(0, sx)
    ex = max(0, ex)

    if sy == ey:
        return lines[sy][sx:ex]
    parts = [lines[sy][sx:], *lines[sy + 1 : ey], lines[ey][:ex]]
    return "\n".join(parts).rstrip("\n")


def _selection_from_rendered(
    selection: Selection, rendered: object
) -> tuple[str, str] | None:
    """Return ``(selected_text, "\\n")`` extracted from a widget's rendered content."""
    text = _extract_logical_selection(selection, str(rendered))
    return None if text is None else (text, "\n")


class _SelectableStatic(Static):
    """Static widget that extracts text selections from its rendered content."""

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Return ``(selected_text, "\\n")`` for the current mouse selection."""
        return _selection_from_rendered(selection, self._render())


class TextBlock(_SelectableStatic):
    """Static selectable text block representing a committed or streaming OutputChunk."""

    def __init__(self, chunk: OutputChunk, width: int) -> None:
        super().__init__(chunk_to_text(chunk, width=width), markup=False, classes="text")
        self._chunk = chunk
        self._rendered_width = width

    def set_chunk(self, chunk: OutputChunk, width: int) -> None:
        """Replace the underlying OutputChunk and re-render if content or width changed."""
        if chunk == self._chunk and width == self._rendered_width:
            return
        self._chunk = chunk
        self._rendered_width = width
        self.update(chunk_to_text(chunk, width=width))

    def rewrap(self, width: int) -> None:
        """Re-render markdown or full-width prompt chunks when the container width changes."""
        if width <= 0 or width == self._rendered_width:
            return
        self._rendered_width = width
        if self._chunk.format == "markdown" or self._chunk.full_width:
            self.update(chunk_to_text(self._chunk, width=width))


def _style_thinking_label(duration: float) -> Content:
    """Build a multi-toned Content label for a ThinkingBlock."""
    text = Text()
    text.append("Thought", style=style("thinking.label"))
    if duration > 0:
        text.append(": ", style=style("thinking.duration"))
        text.append(_duration_label(duration), style=style("thinking.duration"))
    return Content.from_rich_text(text)


def _style_tool_label(title: str, status: str) -> Content:
    """Build a multi-toned Content label for a ToolCallBlock."""
    text = Text()
    body = title
    suffix = ""
    for token in (" (declined)", " (skipped)"):
        if body.endswith(token):
            suffix = token
            body = body[: -len(token)]
            break
    if body.startswith("$ "):
        command_style = style("result.error") if status == "error" else style("detail.command")
        text.append("$ ", style=style("detail.command.prompt"))
        text.append(body[2:], style=command_style)
    else:
        status_key = status if status in ("ok", "error", "declined", "skipped") else "ok"
        mark_style = style(f"tool.mark.{status_key}")
        mark, _, rest = body.partition(" ")
        text.append(mark, style=mark_style)
        if rest:
            text.append(" ")
            if " · " in rest:
                name, summary = rest.split(" · ", 1)
                text.append(name, style=style("tool.name"))
                text.append(" · ", style=style("tool.sep"))
                text.append(summary, style=style("tool.summary"))
            else:
                text.append(rest, style=style("tool.name"))
    if suffix:
        text.append(suffix, style=style("tool.suffix"))
    return Content.from_rich_text(text)


def _style_step_label(
    *,
    commands: int = 0,
    edits: int = 0,
    thoughts: int = 0,
    reads: int = 0,
    tools: int = 0,
    has_error: bool = False,
    has_warn: bool = False,
) -> Content:
    """Return the plain StepBlock summary label so CSS controls its color states."""
    del has_error, has_warn
    return Content(
        format_step_title(
            commands=commands,
            edits=edits,
            thoughts=thoughts,
            reads=reads,
            tools=tools,
        )
    )


def _style_exploration_label(read_count: int, failed_count: int = 0) -> Text:
    """Build the compact ``→ Explored: N reads`` row for grouped read tools."""
    text = Text()
    text.append("→ ", style=style("tool.explore.arrow"))
    text.append("Explored: ", style=style("tool.explore.label"))
    noun = "read" if read_count == 1 else "reads"
    text.append(f"{read_count} {noun}", style=style("tool.explore.count"))
    if failed_count:
        text.append(f" · {failed_count} failed", style=style("tool.explore.error"))
    return text


def _apply_styled_label(block: Collapsible, styled: Content) -> None:
    """Assign a styled ``Content`` to ``block._title.label``, bypassing plain-text equality."""
    block._title.label = Content("")
    block._title.label = styled


class _SelectableCollapsibleTitle(CollapsibleTitle):
    """Collapsible title that supports text selection."""

    ALLOW_SELECT = True

    def _update_label(self) -> None:
        """Render the label, omitting the chevron when the block has no symbols."""
        assert isinstance(self.label, Content)
        symbol = self.collapsed_symbol if self.collapsed else self.expanded_symbol
        if symbol:
            self.update(Content.assemble(symbol, " ", self.label))
        else:
            self.update(self.label)

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Return ``(selected_text, "\\n")`` for the current mouse selection."""
        return _selection_from_rendered(selection, self._render())


class _StyledTitleCollapsible(Collapsible):
    """Collapsible widget that keeps a multi-toned Content title label synced."""

    def __init__(
        self,
        *children: Widget,
        title: str = "Toggle",
        collapsed: bool = True,
        collapsed_symbol: str = "▶",
        expanded_symbol: str = "▼",
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(
            *children,
            title=title,
            collapsed=collapsed,
            collapsed_symbol=collapsed_symbol,
            expanded_symbol=expanded_symbol,
            name=name,
            id=id,
            classes=classes,
            disabled=disabled,
        )
        # Collapsible constructs its title internally; swap in a selectable title so
        # StepBlock / ThinkingBlock / ToolCallBlock headers can be selected and copied.
        self._title = _SelectableCollapsibleTitle(
            label=title,
            collapsed_symbol=collapsed_symbol,
            expanded_symbol=expanded_symbol,
            collapsed=collapsed,
        )
        styled = getattr(self, "_styled_label", None)
        if styled is not None:
            _apply_styled_label(self, styled)

    def _watch_title(self, title: str) -> None:
        """Keep the multi-toned Content label synced when ``title`` changes."""
        styled = getattr(self, "_styled_label", None)
        if styled is not None:
            _apply_styled_label(self, styled)
        else:
            self._title.label = title


class ThinkingBlock(_StyledTitleCollapsible):
    """Block displaying a single extended-thinking segment with its reasoning visible."""

    def __init__(self, item: ThinkingItem) -> None:
        title = _format_thinking_title(item.duration)
        self._styled_label = _style_thinking_label(item.duration)
        super().__init__(
            _SelectableStatic(
                Text(item.text.rstrip("\n"), style=style("thinking.body")),
                markup=False,
            ),
            title=title,
            collapsed=False,
            collapsed_symbol="",
            expanded_symbol="",
            classes="thinking",
        )
        _apply_styled_label(self, self._styled_label)


class ExplorationBlock(_SelectableStatic):
    """Compact row summarizing consecutive read/search tool calls in a StepBlock."""

    def __init__(self, item: ToolCallItem) -> None:
        super().__init__(Text(""), markup=False, classes="explored")
        self.read_count = 0
        self.failed_count = 0
        self.items: list[ToolCallItem] = []
        self.add(item)

    def add(self, item: ToolCallItem) -> None:
        """Record another read tool call and refresh the compact summary row."""
        self.read_count += 1
        if item.status == "error":
            self.failed_count += 1
        self.items.append(item)
        self.update(_style_exploration_label(self.read_count, self.failed_count))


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


def _format_tool_detail(item: ToolCallItem) -> Text:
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


class ToolCallBlock(_StyledTitleCollapsible):
    """Block displaying a single finished tool call with its output visible."""

    def __init__(self, item: ToolCallItem) -> None:
        title = format_tool_call(item.name, item.args_preview, item.status, item.args_full)
        self._styled_label = _style_tool_label(title, item.status)
        detail = _format_tool_detail(item)
        classes = f"tool {item.status}"
        if not detail.plain.strip():
            classes += " empty-body"
        super().__init__(
            _SelectableStatic(detail, markup=False),
            title=title,
            collapsed=False,
            collapsed_symbol="",
            expanded_symbol="",
            classes=classes,
        )
        _apply_styled_label(self, self._styled_label)


class StepBlock(_StyledTitleCollapsible):
    """Collapsible group of consecutive thinking and tool-call blocks between prose chunks."""

    def __init__(self, first: ThinkingItem | ToolCallItem | None = None) -> None:
        self.command_count = 0
        self.edit_count = 0
        self.thinking_count = 0
        self.read_count = 0
        self.tool_count = 0
        self._has_error = False
        self._has_warn = False
        self.step_widgets: list[ThinkingBlock | ToolCallBlock | ExplorationBlock] = []
        self._contents_container: Collapsible.Contents | None = None
        self._styled_label = _style_step_label()
        super().__init__(
            title=format_step_title(),
            collapsed=True,
            collapsed_symbol="󰅂",
            expanded_symbol="󰅀",
            classes="step -collapsed",
        )
        _apply_styled_label(self, self._styled_label)
        if first is not None:
            self.append_step_item(first)

    def compose(self) -> ComposeResult:
        """Yield the collapsible title and contents container."""
        yield self._title
        container = self.Contents()
        self._contents_container = container
        with container:
            yield from self._contents_list

    def _refresh_step_header(self) -> None:
        """Sync the summary title and multi-toned label with the category counts."""
        counts = {
            "commands": self.command_count,
            "edits": self.edit_count,
            "thoughts": self.thinking_count,
            "reads": self.read_count,
            "tools": self.tool_count,
        }
        self._styled_label = _style_step_label(
            **counts,
            has_error=self._has_error,
            has_warn=self._has_warn,
        )
        self.title = format_step_title(**counts)

    def append_step_item(
        self, item: ThinkingItem | ToolCallItem
    ) -> ThinkingBlock | ToolCallBlock | ExplorationBlock:
        """Mount a thinking/tool item inside this step group and update counts."""
        widget: ThinkingBlock | ToolCallBlock | ExplorationBlock
        if isinstance(item, ThinkingItem):
            widget = ThinkingBlock(item)
            self.thinking_count += 1
        elif item.name in _READ_TOOLS:
            self.read_count += 1
            if item.status == "error":
                self._has_error = True
            elif item.status in ("declined", "skipped"):
                self._has_warn = True
            if self.step_widgets and isinstance(self.step_widgets[-1], ExplorationBlock):
                existing = self.step_widgets[-1]
                existing.add(item)
                self._refresh_step_header()
                return existing
            widget = ExplorationBlock(item)
        else:
            widget = ToolCallBlock(item)
            if item.name in _COMMAND_TOOLS:
                self.command_count += 1
            elif item.name in _EDIT_TOOLS:
                self.edit_count += 1
            else:
                self.tool_count += 1
            if item.status == "error":
                self._has_error = True
            elif item.status in ("declined", "skipped"):
                self._has_warn = True
        self.step_widgets.append(widget)
        self._refresh_step_header()
        if self._contents_container is not None and self._contents_container.is_attached:
            if self._contents_container._pending_children:
                self._contents_container.compose_add_child(widget)
            else:
                self._contents_container.mount(widget)
        else:
            self._contents_list.append(widget)
        return widget
