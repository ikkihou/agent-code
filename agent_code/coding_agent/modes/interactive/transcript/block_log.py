"""Scrollable conversation container (BlockLog) with layout, trimming, and auto-scroll."""

from __future__ import annotations

from collections.abc import Callable
from weakref import WeakSet

from textual.containers import VerticalScroll
from textual.events import Resize
from textual.widget import Widget
from textual.widgets import Collapsible

from ..layout import BLOCK_GUTTER
from .blocks import StepBlock, TextBlock


class BlockLog(VerticalScroll):
    """Scrollable container of mounted conversation blocks.

    This widget owns only viewport concerns: width, block trimming, auto-scroll, and
    re-wrapping on resize. Incremental transcript composition lives in the
    ``TranscriptView`` presenter.
    """

    can_focus = True
    MAX_BLOCKS: int = 2000

    def __init__(self, *, id: str | None = None) -> None:
        super().__init__(id=id)
        self._block_count = 0
        self._auto_scroll = True
        self._last_width = 0
        self._removing: WeakSet[Widget] = WeakSet()
        self._removed_callback: Callable[[list[Widget]], None] | None = None

    @property
    def block_count(self) -> int:
        """Return the number of mounted active blocks."""
        return self._block_count

    def set_removed_callback(self, callback: Callable[[list[Widget]], None] | None) -> None:
        """Register a callback invoked whenever blocks are trimmed or cleared."""
        self._removed_callback = callback

    def content_width(self) -> int:
        """Return the inner wrap/pad width after subtracting left and right ``BLOCK_GUTTER``."""
        width = self.scrollable_content_region.width
        if width <= 0:
            width = self.size.width if self.size.width > 0 else 80
        return max(1, width - 2 * BLOCK_GUTTER)

    def _mark_removing(self, widget: Widget) -> None:
        self._removing.add(widget)

    def active_children(self) -> list[Widget]:
        """Return mounted block widgets excluding those scheduled for removal."""
        return [child for child in self.children if child not in self._removing]

    def clear_blocks(self) -> None:
        """Remove all mounted conversation blocks and reset scrollback state."""
        removed = list(self.children)
        for child in removed:
            self._mark_removing(child)
            if child.is_attached:
                child.remove()
        self._block_count = 0
        self._auto_scroll = True
        if self._removed_callback is not None and removed:
            self._removed_callback(removed)

    def remove_block(self, widget: Widget) -> None:
        """Remove one tracked block, marking it inactive immediately."""
        active = any(child is widget for child in self.active_children())
        self._mark_removing(widget)
        if widget.is_attached:
            widget.remove()
        if active:
            self._block_count = max(0, self._block_count - 1)

    def mount_block(self, widget: Widget, *, gap: bool) -> None:
        """Mount ``widget``, schedule trimming, and keep pinned scroll at the bottom."""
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
        self.rewrap_blocks()
        self.call_after_refresh(self.rewrap_blocks)

    def rewrap_blocks(self) -> None:
        """Update all child TextBlocks to the current ``content_width()``."""
        width = self.content_width()
        if width <= 0 or width == self._last_width:
            return
        self._last_width = width
        for child in self.active_children():
            if isinstance(child, TextBlock):
                child.rewrap(width)

    def _trim_excess_blocks(self) -> None:
        """Remove oldest mounted block widgets when ``_block_count`` exceeds ``MAX_BLOCKS``."""
        excess = self._block_count - self.MAX_BLOCKS
        if excess <= 0:
            return
        removable = self.active_children()[:excess]
        for child in removable:
            self._mark_removing(child)
            child.remove()
        self._block_count -= len(removable)
        if self._removed_callback is not None and removable:
            self._removed_callback(removable)

    def plain_text(self) -> str:
        """Return concatenated plain text of all mounted blocks."""
        parts: list[str] = []
        for child in self.active_children():
            if isinstance(child, TextBlock):
                parts.append(str(child.content))
            elif isinstance(child, Collapsible):
                parts.append(str(child.title))
        return "".join(parts)
