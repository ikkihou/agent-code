"""Terminal OS adapters: hardware cursor visibility and clipboard integration."""

from __future__ import annotations

import asyncio
import subprocess
import sys
from typing import Any

from textual.app import App
from textual.screen import Screen


class TerminalAdapter:
    """Encapsulates raw terminal escape writes and macOS clipboard fallback."""

    def __init__(self, app: App[Any]) -> None:
        self._app = app
        self._clipboard_tasks: set[asyncio.Task[None]] = set()

    def set_cursor_visible(self, visible: bool) -> None:
        """Show or hide the hardware cursor so IME windows anchor to the caret."""
        driver = self._app._driver
        if driver is None or self._app.is_headless:
            return
        driver.write("\x1b[?25h" if visible else "\x1b[?25l")
        driver.flush()

    def copy_to_clipboard(self, text: str) -> None:
        """Copy via Textual's OSC 52 path and also pipe to ``pbcopy`` on macOS."""
        if sys.platform == "darwin" and not self._app.is_headless:
            task = asyncio.create_task(asyncio.to_thread(_pbcopy, text))
            self._clipboard_tasks.add(task)
            task.add_done_callback(self._clipboard_tasks.discard)

    def copy_selection(self, screen: Screen[Any]) -> bool:
        """Copy and clear any active text selection; return True when text was copied."""
        selection = screen.get_selected_text()
        if not selection:
            return False
        self._app.copy_to_clipboard(selection)
        screen.clear_selection()
        return True

    def close(self) -> None:
        """Cancel pending clipboard helper tasks."""
        for task in list(self._clipboard_tasks):
            task.cancel()
        self._clipboard_tasks.clear()


def _pbcopy(text: str) -> None:
    """Write ``text`` to the macOS clipboard via ``pbcopy``."""
    try:
        subprocess.run(
            ["pbcopy"],
            input=text.encode("utf-8"),
            timeout=2,
            check=False,
            capture_output=True,
        )
    except OSError, subprocess.SubprocessError:
        pass
