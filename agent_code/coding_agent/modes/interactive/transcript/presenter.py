"""Incremental transcript-to-block presenter: streaming coalescing and block grouping."""

from __future__ import annotations

from textual.widget import Widget
from textual.widgets import Collapsible

from agent_code.presentation import OutputChunk, ThinkingItem, ToolCallItem, TranscriptItem

from .block_log import BlockLog
from .blocks import ExplorationBlock, StepBlock, TextBlock, ThinkingBlock, ToolCallBlock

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


class TranscriptView:
    """Builds and updates conversation block widgets inside a ``BlockLog``."""

    def __init__(self, log: BlockLog) -> None:
        self._log = log
        self._prev_was_text = False
        self._current_step: StepBlock | None = None
        self._streaming_text: TextBlock | None = None
        self._stream_rendered_chars = 0
        log.set_removed_callback(self._on_blocks_removed)

    @property
    def stream_rendered_chars(self) -> int:
        """Return how many characters of the open paragraph were last rendered."""
        return self._stream_rendered_chars

    @property
    def has_streaming_block(self) -> bool:
        """Return True while an unfinalized streaming TextBlock is mounted."""
        return self._streaming_text is not None

    def _on_blocks_removed(self, removed: list[Widget]) -> None:
        """Forget references to blocks removed by trimming or clearing."""
        for widget in removed:
            if widget is self._current_step:
                self._current_step = None
            if widget is self._streaming_text:
                self._streaming_text = None
                self._stream_rendered_chars = 0

    def clear(self) -> None:
        """Remove all blocks and reset grouping/streaming state."""
        self._log.clear_blocks()
        self._current_step = None
        self._streaming_text = None
        self._stream_rendered_chars = 0
        self._prev_was_text = False

    def _drop_streaming_text(self) -> None:
        """Remove an unfinalized streaming TextBlock if one is mounted."""
        if self._streaming_text is None:
            return
        target = self._streaming_text
        self._streaming_text = None
        self._stream_rendered_chars = 0
        self._log.remove_block(target)
        remaining = self._log.active_children()
        self._prev_was_text = bool(remaining and isinstance(remaining[-1], TextBlock))

    def update_streaming_text(self, text: str) -> None:
        """Mount or update an in-flight streaming Markdown TextBlock at the tail of the log."""
        if not text.strip():
            self._drop_streaming_text()
            return
        chunk = OutputChunk(text, format="markdown")
        width = self._log.content_width()
        if self._streaming_text is not None:
            if should_coalesce_stream_render(self._stream_rendered_chars, len(text)):
                return
            self._streaming_text.set_chunk(chunk, width)
            self._stream_rendered_chars = len(text)
            self._log.call_after_refresh(self._log._scroll_to_end_if_pinned)
            return
        self._current_step = None
        gap = (
            self._log.block_count > 0
            and not self._prev_was_text
            and not chunk.text.startswith("\n")
        )
        block = TextBlock(chunk, width)
        self._streaming_text = block
        self._stream_rendered_chars = len(text)
        self._mount_block(block, gap=gap)
        self._prev_was_text = True

    def _finalize_streaming_text(self, chunk: OutputChunk) -> None:
        """Apply the committed markdown chunk to the in-flight streaming block."""
        assert self._streaming_text is not None
        self._streaming_text.set_chunk(chunk, self._log.content_width())
        self._streaming_text = None
        self._stream_rendered_chars = 0
        self._prev_was_text = True
        self._log.call_after_refresh(self._log._scroll_to_end_if_pinned)

    def append_chunk(self, chunk: OutputChunk) -> None:
        """Close any active StepBlock and mount (or finalize) a static TextBlock."""
        self._current_step = None
        if self._streaming_text is not None:
            if chunk.format == "markdown":
                self._finalize_streaming_text(chunk)
                return
            self._drop_streaming_text()
        gap = (
            self._log.block_count > 0
            and not self._prev_was_text
            and not chunk.text.startswith("\n")
        )
        self._mount_block(TextBlock(chunk, self._log.content_width()), gap=gap)
        self._prev_was_text = True

    def append_step(self, item: ThinkingItem | ToolCallItem) -> None:
        """Append a thinking or tool item to the active StepBlock, or mount a new StepBlock."""
        self._drop_streaming_text()
        if self._current_step is not None:
            self._current_step.append_step_item(item)
            self._log.call_after_refresh(self._log._scroll_to_end_if_pinned)
            return
        gap = self._log.block_count > 0 and not self._prev_was_text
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
        self._log.mount_block(widget, gap=gap)

    def toggle_latest_fold(self) -> bool:
        """Toggle the collapsed state of the most recent foldable block; return True if found."""
        for child in reversed(self._log.active_children()):
            if isinstance(child, StepBlock):
                child.toggle_fold()
                return True
            if isinstance(child, Collapsible):
                child.collapsed = not child.collapsed
                return True
        return False


__all__ = [
    "ExplorationBlock",
    "STREAM_COALESCE_GROWTH_CHARS",
    "STREAM_COALESCE_MIN_CHARS",
    "StepBlock",
    "TextBlock",
    "ThinkingBlock",
    "ToolCallBlock",
    "TranscriptView",
    "should_coalesce_stream_render",
]
