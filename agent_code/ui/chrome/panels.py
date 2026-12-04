"""Textual display panels for the REPL chrome: LivePanel, QuestionLine, and StatusBar."""

from __future__ import annotations

import time
from pathlib import Path

from rich.text import Text
from textual.events import Resize
from textual.widgets import Static

from ...runtime import RuntimeState
from .status import GitInfo, read_git, render_status


class LivePanel(Static):
    """Displays in-progress turn state: spinner and pending preview."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(Text(), markup=False, name=name, id=id, classes=classes, disabled=disabled)


class QuestionLine(Static):
    """Displays the single-line pending approval or choice question."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(Text(), markup=False, name=name, id=id, classes=classes, disabled=disabled)


class StatusBar(Static):
    """Bottom status bar showing permission mode, cwd, Git status, context usage, and model."""

    GIT_TTL = 2.0

    def __init__(
        self,
        state: RuntimeState,
        cwd: Path | None = None,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
    ) -> None:
        super().__init__(
            render_status(state, cwd=cwd),
            markup=False,
            name=name,
            id=id,
            classes=classes,
            disabled=disabled,
        )
        self._state = state
        self._cwd = cwd
        self._git = GitInfo()
        self._git_at = 0.0

    def on_mount(self) -> None:
        self.call_after_refresh(self.refresh_status)

    def refresh_status(self) -> None:
        """Re-render the status bar, refreshing cached Git info when ``GIT_TTL`` expires."""
        now = time.monotonic()
        if now - self._git_at >= self.GIT_TTL:
            self._git = read_git(self._cwd)
            self._git_at = now
        self.update(
            render_status(
                self._state,
                cwd=self._cwd,
                git=self._git,
                width=self.content_size.width,
            )
        )

    def on_resize(self, _event: Resize) -> None:
        self.refresh_status()
