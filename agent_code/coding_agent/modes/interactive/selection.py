"""Screen subclass whose drag selection stays anchored while the log auto-scrolls."""

from __future__ import annotations

from textual import events
from textual.geometry import Offset
from textual.screen import Screen
from textual.selection import SelectEnd, SelectStart, SelectState
from textual.widget import Widget


class _ScrollAwareSelectStart(SelectStart):
    """Selection start that tracks its content while the container scrolls."""

    @property
    def pointer_start_offset(self) -> Offset:
        """Return the anchor position in screen space, adjusted for scrolling."""
        return (
            self.container.region.offset
            + self.container_pointer_delta
            - (self.container.scroll_offset - self.container_initial_scroll_offset)
        )


class SelectionScreen(Screen[None]):
    """Default screen with scroll-aware drag selection.

    Textual's selection auto-scroll has two problems when dragging through a scrolled
    log: the start anchor moves in the wrong direction as the container scrolls, and
    the end is not re-resolved under the stationary pointer as new content scrolls
    into view. Both corrupt the selection range being copied.
    """

    def _forward_event(self, event: events.Event) -> None:
        """Fix the selection anchor on mouse down and settle the end on mouse up."""
        if isinstance(event, events.MouseUp) and self._select_state is not None:
            self._refresh_selection_under(event.screen_offset)
        super()._forward_event(event)
        if not isinstance(event, events.MouseDown):
            return
        state = self._select_state
        if state is None or isinstance(state.start, _ScrollAwareSelectStart):
            return
        start = state.start
        fixed_start = _ScrollAwareSelectStart(
            start.container,
            start.container_pointer_delta,
            start.container_initial_offset,
            start.container_initial_scroll_offset,
            start.content_widget,
            start.content_offset,
        )
        self.set_reactive(
            Screen._select_state,
            SelectState(state.screen_offset, fixed_start, state.end),
        )

    def _refresh_selection_under(self, pointer: Offset) -> None:
        """Re-resolve the selection end under ``pointer`` and refresh selections."""
        state = self._select_state
        if state is None:
            return
        select_widget, select_offset = self.get_widget_and_offset_at(pointer.x, pointer.y)
        if select_widget is not None:
            if select_offset is not None:
                content_widget = select_widget
                content_offset = select_offset
                if isinstance(content_widget, Screen):
                    container = content_widget
                else:
                    parent = content_widget.parent
                    container = parent if isinstance(parent, Widget) else content_widget
            else:
                content_widget = None
                container = select_widget
                content_offset = None
            state = state.update_end(
                pointer,
                SelectEnd(container, content_widget, content_offset),
            )
            self.set_reactive(Screen._select_state, state)
        self._watch__select_state(state)

    def _update_select(self) -> None:
        """Refresh the selection end under the pointer after the container scrolls."""
        state = self._select_state
        if state is not None:
            self._refresh_selection_under(state.screen_offset)
