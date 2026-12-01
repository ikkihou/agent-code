"""Conversation scrollback widgets: TextBlock, StepBlock, ThinkingBlock, ToolCallBlock, BlockLog."""

from __future__ import annotations

import json

from rich.text import Text
from textual.app import ComposeResult
from textual.containers import VerticalScroll
from textual.events import Resize
from textual.selection import Selection
from textual.widget import Widget
from textual.widgets import Collapsible, Static

from ..output import OutputChunk, ThinkingItem, ToolCallItem, TranscriptItem
from ..prompt_ui import render_diff
from .events import format_tool_call
from .render import chunk_to_text, diff_line_style
from .theme import PALETTE
from .transcript import format_step_title

BLOCK_GUTTER = 2


def _format_thinking_title(duration: float) -> str:
    """Format the collapsed header for a ThinkingBlock (e.g. ``✻ Thought for 184ms``)."""
    if duration <= 0:
        return "✻ Thought"
    if duration < 1:
        return f"✻ Thought for {max(1, round(duration * 1000))}ms"
    return f"✻ Thought for {duration:.1f}s"


def _extract_visual_selection(selection: Selection, lines: list[str]) -> str | None:
    """Extract selected text across wrapped visual lines with bounds clamping."""
    count = len(lines)
    if count == 0:
        return None

    start = selection.start
    end = selection.end
    sy, sx = (start.y, start.x) if start is not None else (0, 0)
    ey, ex = (count - 1, len(lines[-1])) if end is None else (end.y, end.x)

    if (ey, ex) < (sy, sx):
        sy, sx, ey, ex = ey, ex, sy, sx
    if sy >= count:
        return None
    sy = max(0, sy)
    ey = min(count - 1, max(0, ey))

    if sy == ey:
        return lines[sy][sx:ex]
    parts = [lines[sy][sx:], *lines[sy + 1 : ey], lines[ey][:ex]]
    return "\n".join(parts)


class _SelectableStatic(Static):
    """Static widget that extracts text selections from rendered visual lines."""

    def get_selection(self, selection: Selection) -> tuple[str, str] | None:
        """Return ``(selected_text, "\\n")`` for the current mouse selection."""
        height = self.size.height
        if height <= 0:
            return None
        lines = [self.render_line(y).text.rstrip() for y in range(height)]
        text = _extract_visual_selection(selection, lines)
        return None if text is None else (text, "\n")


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


class ThinkingBlock(Collapsible):
    """Collapsible block displaying a single extended-thinking segment."""

    def __init__(self, item: ThinkingItem) -> None:
        super().__init__(
            _SelectableStatic(Text(item.text), markup=False),
            title=_format_thinking_title(item.duration),
            collapsed=True,
            classes="thinking -collapsed",
        )


def _format_tool_detail(item: ToolCallItem) -> Text:
    """Format expanded tool-call detail (pretty-printed JSON args or unified diff plus result)."""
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
        detail.append("diff:\n", style=PALETTE.muted)
        for line in diff_text.splitlines():
            detail.append(line + "\n", style=diff_line_style(line))
    else:
        detail.append("args: ", style=PALETTE.muted)
        if isinstance(parsed, dict) and parsed:
            detail.append(json.dumps(parsed, indent=2, ensure_ascii=False))
        else:
            detail.append(raw_args or "(none)")

    if item.result:
        if len(detail) and not detail.plain.endswith("\n"):
            detail.append("\n")
        detail.append("\nresult:\n", style=PALETTE.muted)
        result_style = PALETTE.error if item.status == "error" else ""
        detail.append(item.result, style=result_style)
    return detail


class ToolCallBlock(Collapsible):
    """Collapsible block displaying a single finished tool call."""

    def __init__(self, item: ToolCallItem) -> None:
        super().__init__(
            _SelectableStatic(_format_tool_detail(item), markup=False),
            title=format_tool_call(item.name, item.args_preview, item.status, item.args_full),
            collapsed=True,
            classes=f"tool {item.status} -collapsed",
        )


class StepBlock(Collapsible):
    """Collapsible group of consecutive thinking and tool-call blocks between prose chunks."""

    def __init__(self, first: ThinkingItem | ToolCallItem | None = None) -> None:
        self.thinking_count = 0
        self.tool_count = 0
        self.step_widgets: list[ThinkingBlock | ToolCallBlock] = []
        self._contents_container: Collapsible.Contents | None = None
        super().__init__(
            title=format_step_title(0, 0),
            collapsed=True,
            classes="step -collapsed",
        )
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
        self.step_widgets.append(widget)
        title = format_step_title(self.thinking_count, self.tool_count)
        self.title = title
        self._title.label = title
        if self._contents_container is not None and self._contents_container.is_attached:
            if self._contents_container._pending_children:
                self._contents_container.compose_add_child(widget)
            else:
                self._contents_container.mount(widget)
        else:
            self._contents_list.append(widget)
        return widget


class BlockLog(VerticalScroll):
    """Scrollable container of committed TextBlocks and foldable StepBlocks."""

    can_focus = True
    MAX_BLOCKS: int = 2000

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._block_count = 0
        self._prev_was_text = False
        self._current_step: StepBlock | None = None
        self._streaming_text: TextBlock | None = None
        self._auto_scroll = True
        self._last_width = 0

    def content_width(self) -> int:
        """Return the inner wrap/pad width after subtracting left and right ``BLOCK_GUTTER``."""
        width = self.scrollable_content_region.width
        if width <= 0:
            width = self.size.width if self.size.width > 0 else 80
        return max(1, width - 2 * BLOCK_GUTTER)

    def _active_children(self) -> list[Widget]:
        """Return mounted block widgets excluding those scheduled for removal."""
        return [child for child in self.children if not getattr(child, "_removed_block", False)]

    def clear_blocks(self) -> None:
        """Remove all mounted conversation blocks and reset scrollback state."""
        self._current_step = None
        self._streaming_text = None
        self._prev_was_text = False
        self._block_count = 0
        self._auto_scroll = True
        for child in list(self.children):
            setattr(child, "_removed_block", True)
            if child.is_attached:
                child.remove()

    def _drop_streaming_text(self) -> None:
        """Remove an unfinalized streaming TextBlock if one is mounted."""
        if self._streaming_text is None:
            return
        target = self._streaming_text
        self._streaming_text = None
        setattr(target, "_removed_block", True)
        remaining = self._active_children()
        self._prev_was_text = bool(remaining and isinstance(remaining[-1], TextBlock))
        if target.is_attached:
            target.remove()
        self._block_count = max(0, self._block_count - 1)

    def update_streaming_text(self, text: str) -> None:
        """Mount or update an in-flight streaming Markdown TextBlock at the tail of the log."""
        if not text.strip():
            self._drop_streaming_text()
            return
        chunk = OutputChunk(text, format="markdown")
        width = self.content_width()
        if self._streaming_text is not None:
            self._streaming_text.set_chunk(chunk, width)
            self.call_after_refresh(self._scroll_to_end_if_pinned)
            return
        self._current_step = None
        gap = self._block_count > 0 and not self._prev_was_text and not chunk.text.startswith("\n")
        block = TextBlock(chunk, width)
        self._streaming_text = block
        self._mount_block(block, gap=gap)
        self._prev_was_text = True

    def append_chunk(self, chunk: OutputChunk) -> None:
        """Close any active StepBlock and mount (or finalize) a static TextBlock."""
        self._current_step = None
        if self._streaming_text is not None:
            if chunk.format == "markdown":
                self._streaming_text.set_chunk(chunk, self.content_width())
                self._streaming_text = None
                self._prev_was_text = True
                self.call_after_refresh(self._scroll_to_end_if_pinned)
                return
            self._drop_streaming_text()
        gap = self._block_count > 0 and not self._prev_was_text and not chunk.text.startswith("\n")
        self._mount_block(TextBlock(chunk, self.content_width()), gap=gap)
        self._prev_was_text = True

    def append_step(self, item: ThinkingItem | ToolCallItem) -> None:
        """Append a thinking or tool item to the active StepBlock, or mount a new StepBlock."""
        self._drop_streaming_text()
        if self._current_step is not None:
            self._current_step.append_step_item(item)
            self.call_after_refresh(self._scroll_to_end_if_pinned)
            return
        gap = self._block_count > 0 and not self._prev_was_text
        step = StepBlock(item)
        self._current_step = step
        self._mount_block(step, gap=gap)
        self._prev_was_text = False

    def append_item(self, item: TranscriptItem) -> None:
        """Mount any TranscriptItem (OutputChunk, ThinkingItem, or ToolCallItem)."""
        if isinstance(item, OutputChunk):
            self.append_chunk(item)
        else:
            self.append_step(item)

    def _mount_block(self, widget: Widget, *, gap: bool) -> None:
        """Mount ``widget`` into the scroll container, schedule trimming, and auto-scroll."""
        if gap and self._block_count > 0:
            widget.add_class("gap")
        self._block_count += 1
        self.mount(widget)
        self.call_after_refresh(self._trim_excess_blocks)
        self.call_after_refresh(self._scroll_to_end_if_pinned)

    def _scroll_to_end_if_pinned(self) -> None:
        """Scroll to the bottom when auto-scroll is active."""
        if self._auto_scroll:
            self.scroll_end(animate=False)

    def release_anchor(self) -> None:
        """Pause auto-scroll when the user scrolls away from the bottom."""
        super().release_anchor()
        if self.scroll_target_y < self.max_scroll_y:
            self._auto_scroll = False

    def watch_scroll_y(self, old_value: float, new_value: float) -> None:
        """Track vertical scroll offset to pause or resume auto-scroll."""
        super().watch_scroll_y(old_value, new_value)
        if round(new_value) >= self.max_scroll_y:
            self._auto_scroll = True
        elif round(new_value) < round(old_value):
            self._auto_scroll = False

    def on_resize(self, _event: Resize) -> None:
        """Re-wrap committed TextBlocks when the terminal width changes."""
        self._rewrap_blocks()
        self.call_after_refresh(self._rewrap_blocks)

    def _rewrap_blocks(self) -> None:
        """Update all child TextBlocks to the current ``content_width()``."""
        width = self.content_width()
        if width <= 0 or width == self._last_width:
            return
        self._last_width = width
        for child in self._active_children():
            if isinstance(child, TextBlock):
                child.rewrap(width)

    def _trim_excess_blocks(self) -> None:
        """Remove oldest mounted block widgets when ``_block_count`` exceeds ``MAX_BLOCKS``."""
        excess = self._block_count - self.MAX_BLOCKS
        if excess <= 0:
            return
        removable = self._active_children()[:excess]
        for child in removable:
            if child is self._current_step:
                self._current_step = None
            if child is self._streaming_text:
                self._streaming_text = None
            setattr(child, "_removed_block", True)
            child.remove()
        self._block_count -= len(removable)

    def plain_text(self) -> str:
        """Return concatenated plain text of all mounted blocks."""
        parts: list[str] = []
        for child in self._active_children():
            if isinstance(child, TextBlock):
                parts.append(str(child.content))
            elif isinstance(child, Collapsible):
                parts.append(str(child.title))
        return "".join(parts)

    def toggle_latest_fold(self) -> bool:
        """Toggle the collapsed state of the most recent foldable block; return True if found."""
        for child in reversed(self._active_children()):
            if isinstance(child, StepBlock):
                new_collapsed = not child.collapsed
                child.collapsed = new_collapsed
                for sub in child.step_widgets:
                    sub.collapsed = new_collapsed
                return True
            if isinstance(child, Collapsible):
                child.collapsed = not child.collapsed
                return True
        return False
