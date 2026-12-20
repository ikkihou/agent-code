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
    step_summary_parts,
    style,
)


def _duration_label(duration: float) -> str:
    """Format a positive thinking duration as milliseconds under 1s, else seconds."""
    if duration < 1:
        return f"{max(1, round(duration * 1000))}ms"
    return f"{duration:.1f}s"


def _format_thinking_title(duration: float) -> str:
    """Format the collapsed header for a ThinkingBlock (e.g. ``✻ Thought for 184ms``)."""
    if duration <= 0:
        return "✻ Thought"
    return f"✻ Thought for {_duration_label(duration)}"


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
    text.append("✻", style=style("thinking.mark"))
    text.append(" Thought", style=style("thinking.label"))
    if duration > 0:
        text.append(f" for {_duration_label(duration)}", style=style("thinking.duration"))
    return Content.from_rich_text(text)


def _style_tool_label(title: str, status: str) -> Content:
    """Build a multi-toned Content label for a ToolCallBlock."""
    status_key = status if status in ("ok", "error", "declined", "skipped") else "ok"
    mark_style = style(f"tool.mark.{status_key}")
    text = Text()
    mark, _, rest = title.partition(" ")
    text.append(mark, style=mark_style)
    if not rest:
        return Content.from_rich_text(text)
    text.append(" ")
    suffix = ""
    for token in (" (declined)", " (skipped)"):
        if rest.endswith(token):
            suffix = token
            rest = rest[: -len(token)]
            break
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
    thinking_count: int,
    tool_count: int,
    *,
    has_error: bool = False,
    has_warn: bool = False,
) -> Content:
    """Build a multi-toned Content label for a StepBlock."""
    text = Text()
    text.append("✻ ", style=style("step.mark"))
    parts = step_summary_parts(thinking_count, tool_count)
    if not parts:
        text.append("0 steps", style=style("step.empty"))
        return Content.from_rich_text(text)
    if has_error:
        tool_style = style("step.tools.error")
    elif has_warn:
        tool_style = style("step.tools.warn")
    else:
        tool_style = style("step.tools")
    for index, (kind, label) in enumerate(parts):
        if index:
            text.append(", ", style=style("step.sep"))
        label_style = style("step.thinking") if kind == "thinking" else tool_style
        text.append(label, style=label_style)
    return Content.from_rich_text(text)


def _apply_styled_label(block: Collapsible, styled: Content) -> None:
    """Assign a styled ``Content`` to ``block._title.label``, bypassing plain-text equality."""
    block._title.label = Content("")
    block._title.label = styled


class _SelectableCollapsibleTitle(CollapsibleTitle):
    """Collapsible title that supports text selection."""

    ALLOW_SELECT = True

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
    """Collapsible block displaying a single extended-thinking segment."""

    def __init__(self, item: ThinkingItem) -> None:
        title = _format_thinking_title(item.duration)
        self._styled_label = _style_thinking_label(item.duration)
        super().__init__(
            _SelectableStatic(
                Text(item.text.rstrip("\n"), style=style("thinking.body")),
                markup=False,
            ),
            title=title,
            collapsed=True,
            collapsed_symbol="󰅂",
            expanded_symbol="󰅀",
            classes="thinking -collapsed",
        )
        _apply_styled_label(self, self._styled_label)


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


def _format_tool_detail(item: ToolCallItem) -> Text:
    """Format expanded tool-call detail (pretty-printed args or unified diff plus result)."""
    detail = Text()
    raw_args = item.args_full or item.args_preview
    parsed: object = None
    if raw_args:
        try:
            parsed = json.loads(raw_args)
        except TypeError, ValueError:
            parsed = None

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
    elif (
        item.name == "bash" and isinstance(parsed, dict) and isinstance(parsed.get("command"), str)
    ):
        detail.append("$ ", style=style("detail.command.prompt"))
        detail.append(str(parsed["command"]), style=style("detail.command"))
        extras = {k: v for k, v in parsed.items() if k != "command"}
        if extras:
            detail.append("\n")
            _append_dict_args(detail, extras)
    elif isinstance(parsed, dict) and parsed:
        _append_dict_args(detail, parsed)
    else:
        detail.append("args: ", style=style("detail.args.label"))
        detail.append(raw_args or "(none)", style=style("detail.args.empty"))

    if item.result:
        if len(detail) and not detail.plain.endswith("\n"):
            detail.append("\n")
        label_style = (
            style("result.label.error") if item.status == "error" else style("result.label")
        )
        detail.append("\nresult:\n", style=label_style)
        result_style = style("result.error") if item.status == "error" else style("result")
        detail.append(item.result.rstrip("\n"), style=result_style)
    return detail


class ToolCallBlock(_StyledTitleCollapsible):
    """Collapsible block displaying a single finished tool call."""

    def __init__(self, item: ToolCallItem) -> None:
        title = format_tool_call(item.name, item.args_preview, item.status, item.args_full)
        self._styled_label = _style_tool_label(title, item.status)
        super().__init__(
            _SelectableStatic(_format_tool_detail(item), markup=False),
            title=title,
            collapsed=True,
            collapsed_symbol="󰅂",
            expanded_symbol="󰅀",
            classes=f"tool {item.status} -collapsed",
        )
        _apply_styled_label(self, self._styled_label)


class StepBlock(_StyledTitleCollapsible):
    """Collapsible group of consecutive thinking and tool-call blocks between prose chunks."""

    def __init__(self, first: ThinkingItem | ToolCallItem | None = None) -> None:
        self.thinking_count = 0
        self.tool_count = 0
        self._has_error = False
        self._has_warn = False
        self.step_widgets: list[ThinkingBlock | ToolCallBlock] = []
        self._contents_container: Collapsible.Contents | None = None
        self._styled_label = _style_step_label(0, 0)
        super().__init__(
            title=format_step_title(0, 0),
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

    def append_step_item(self, item: ThinkingItem | ToolCallItem) -> ThinkingBlock | ToolCallBlock:
        """Mount a ThinkingBlock or ToolCallBlock inside this step group and update counts."""
        if isinstance(item, ThinkingItem):
            widget: ThinkingBlock | ToolCallBlock = ThinkingBlock(item)
            self.thinking_count += 1
        else:
            widget = ToolCallBlock(item)
            self.tool_count += 1
            if item.status == "error":
                self._has_error = True
            elif item.status in ("declined", "skipped"):
                self._has_warn = True
        self.step_widgets.append(widget)
        title = format_step_title(self.thinking_count, self.tool_count)
        self._styled_label = _style_step_label(
            self.thinking_count,
            self.tool_count,
            has_error=self._has_error,
            has_warn=self._has_warn,
        )
        self.title = title
        if self._contents_container is not None and self._contents_container.is_attached:
            if self._contents_container._pending_children:
                self._contents_container.compose_add_child(widget)
            else:
                self._contents_container.mount(widget)
        else:
            self._contents_list.append(widget)
        return widget
