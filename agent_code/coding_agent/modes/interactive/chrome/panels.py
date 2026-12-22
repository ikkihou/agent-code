"""Textual display panels for the REPL chrome: LivePanel, QuestionLine, and status widgets."""

from __future__ import annotations

from collections.abc import Callable

from rich.text import Text
from textual.events import Resize
from textual.widgets import Static

from .status import StatusInfoView, StatusView, render_status, render_status_info


def _rich_text_key(text: Text) -> tuple[str, tuple[tuple[int, int, str], ...]]:
    """Return a hashable fingerprint of a Rich ``Text``'s visible content and styles."""
    return (
        text.plain,
        tuple((span.start, span.end, str(span.style)) for span in text.spans),
    )


class _MarkupFreeStatic(Static):
    """Static panel that renders plain Rich text without markup parsing."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(Text(), markup=False, name=name, id=id, classes=classes, disabled=disabled)


class LivePanel(_MarkupFreeStatic):
    """Displays in-progress turn state: spinner and pending preview."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes, disabled=disabled)
        self._last_key: tuple[str, tuple[tuple[int, int, str], ...]] | None = None
        self._line_count = 0

    def show(self, text: Text) -> None:
        """Update the Live panel without re-laying out frames that keep the same height."""
        key = _rich_text_key(text)
        if key == self._last_key:
            return
        line_count = text.plain.count("\n") + 1
        self._last_key = key
        layout = line_count != self._line_count
        self._line_count = line_count
        self.update(text, layout=layout)


class QuestionLine(_MarkupFreeStatic):
    """Displays the single-line pending approval or choice question."""


class StatusInfo(_MarkupFreeStatic):
    """Prompt status panel showing permission mode, model, and provider."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes, disabled=disabled)
        self._last_key: tuple[str, tuple[tuple[int, int, str], ...]] | None = None

    def show(self, view: StatusInfoView) -> None:
        """Render a fresh immutable status-info snapshot, skipping identical frames."""
        text = render_status_info(view)
        key = _rich_text_key(text)
        if key == self._last_key:
            return
        self._last_key = key
        self.update(text)


class StatusBar(_MarkupFreeStatic):
    """Bottom status line showing cwd, branch, and context usage."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(name=name, id=id, classes=classes, disabled=disabled)
        self._provider: Callable[[int], StatusView] | None = None
        self._last_key: tuple[str, tuple[tuple[int, int, str], ...]] | None = None

    def set_provider(self, provider: Callable[[int], StatusView]) -> None:
        """Attach the presenter callback used to resolve resize snapshots."""
        self._provider = provider

    def show(self, view: StatusView, width: int = 0) -> None:
        """Render a status snapshot for the current widget width."""
        resolved_width = width or self.content_size.width
        text = render_status(view, width=resolved_width)
        key = _rich_text_key(text)
        if key == self._last_key:
            return
        self._last_key = key
        self.update(text)

    def refresh_status(self) -> None:
        """Re-render from the attached provider (used on resize)."""
        if self._provider is not None:
            self.show(self._provider(self.content_size.width), self.content_size.width)

    def on_resize(self, _event: Resize) -> None:
        self.refresh_status()
