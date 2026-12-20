"""Scrollable conversation log container (BlockLog) and streaming Markdown coalescing."""

from __future__ import annotations

from textual.containers import VerticalScroll
from textual.events import Resize
from textual.widget import Widget
from textual.widgets import Collapsible

from .....presentation import OutputChunk, ThinkingItem, ToolCallItem, TranscriptItem
from .blocks import StepBlock, TextBlock

BLOCK_GUTTER = 2

# Streaming Markdown re-renders the whole open paragraph on every delta, which is O(n^2)
# over a long answer. Short paragraphs stay perfectly live; once the open paragraph grows
# past STREAM_COALESCE_MIN_CHARS the tail is only re-laid-out every
# STREAM_COALESCE_GROWTH_CHARS characters. Coalescing is lossless: every call receives the
# cumulative text, and the finalizing chunk render always wins.
STREAM_COALESCE_MIN_CHARS = 2000
STREAM_COALESCE_GROWTH_CHARS = 512


def should_coalesce_stream_render(rendered_chars: int, pending_chars: int) -> bool:
    """Return True when a streaming re-render of ``pending_chars`` may be skipped."""
    if pending_chars <= STREAM_COALESCE_MIN_CHARS:
        return False
    return pending_chars - rendered_chars < STREAM_COALESCE_GROWTH_CHARS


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
        self._stream_rendered_chars = 0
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
        self._stream_rendered_chars = 0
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
        self._stream_rendered_chars = 0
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
            if should_coalesce_stream_render(self._stream_rendered_chars, len(text)):
                return
            self._streaming_text.set_chunk(chunk, width)
            self._stream_rendered_chars = len(text)
            self.call_after_refresh(self._scroll_to_end_if_pinned)
            return
        self._current_step = None
        gap = self._block_count > 0 and not self._prev_was_text and not chunk.text.startswith("\n")
        block = TextBlock(chunk, width)
        self._streaming_text = block
        self._stream_rendered_chars = len(text)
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
                    if isinstance(sub, Collapsible):
                        sub.collapsed = new_collapsed
                return True
            if isinstance(child, Collapsible):
                child.collapsed = not child.collapsed
                return True
        return False
