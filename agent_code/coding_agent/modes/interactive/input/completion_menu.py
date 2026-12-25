"""Autocomplete popup menu controller for the Textual prompt."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from rich.text import Text
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from agent_code.coding_agent import CompletionSource, Suggestion
from agent_code.presentation import style

if TYPE_CHECKING:
    from .prompt import PromptInput


def format_suggestion_option(suggestion: Suggestion, pad_width: int) -> Text:
    """Format a completion candidate with a left token column and a dimmed meta description."""
    label = Text()
    label.append(suggestion.insert, style=style("completion.insert"))
    if suggestion.meta and suggestion.meta != suggestion.insert:
        gap = max(2, pad_width - len(suggestion.insert) + 2)
        label.append(" " * gap)
        label.append(suggestion.meta, style=style("completion.meta"))
    return label


class CompletionController:
    """Manages the autocomplete OptionList menu and text replacement for PromptInput."""

    def __init__(
        self,
        source: CompletionSource,
        menu: OptionList,
        prompt: PromptInput,
    ) -> None:
        self.source = source
        self._menu = menu
        self._prompt = prompt
        self.suggestions: list[Suggestion] = []
        self.replace_len = 0
        self._context_line: str | None = None
        self._refresh_generation = 0
        self._refresh_task: asyncio.Task[None] | None = None

    @property
    def is_open(self) -> bool:
        """Return True when the completion menu is currently visible."""
        return bool(self._menu.display)

    def text_before_cursor(self) -> str:
        """Return the text on the cursor's current line up to the cursor column."""
        lines = self._prompt.text.split("\n")
        if not lines:
            return ""
        row, col = self._prompt.cursor_location
        row = min(max(row, 0), len(lines) - 1)
        line = lines[row]
        col = min(max(col, 0), len(line))
        return line[:col]

    def _invalidate_pending(self) -> None:
        """Cancel an in-flight async refresh and bump its generation."""
        self._refresh_generation += 1
        task = self._refresh_task
        self._refresh_task = None
        if task is None or task.done():
            return
        try:
            current = asyncio.current_task()
        except RuntimeError:
            current = None
        if task is not current:
            task.cancel()

    def refresh(self) -> None:
        """Compute suggestions synchronously for the cursor line and update the menu."""
        self._invalidate_pending()
        line = self.text_before_cursor()
        suggestions, replace_len = self.source.suggestions(line)
        self._apply_suggestions(line, suggestions, replace_len)

    def request_refresh(self) -> None:
        """Refresh suggestions, discarding stale state and offloading I/O work."""
        line = self.text_before_cursor()
        self._invalidate_pending()
        if not self.source.requires_thread(line):
            suggestions, replace_len = self.source.suggestions(line)
            self._apply_suggestions(line, suggestions, replace_len)
            return
        self._close_menu()
        generation = self._refresh_generation
        self._refresh_task = asyncio.create_task(self._refresh_async(line, generation))

    async def _refresh_async(self, line: str, generation: int) -> None:
        try:
            suggestions, replace_len = await self.source.suggestions_async(line)
        except asyncio.CancelledError:
            raise
        except Exception:
            if generation == self._refresh_generation:
                self._close_menu()
            return
        finally:
            if self._refresh_task is asyncio.current_task():
                self._refresh_task = None
        if generation != self._refresh_generation or self.text_before_cursor() != line:
            return
        self._apply_suggestions(line, suggestions, replace_len)

    def _apply_suggestions(
        self,
        line: str,
        suggestions: list[Suggestion],
        replace_len: int,
    ) -> None:
        if not suggestions or any(s.insert == line for s in suggestions):
            self._close_menu()
            return
        self.suggestions = suggestions
        self.replace_len = replace_len
        self._context_line = line
        self._menu.clear_options()
        pad_width = max((len(s.insert) for s in suggestions), default=0)
        self._menu.add_options(
            [
                Option(format_suggestion_option(s, pad_width), id=str(i))
                for i, s in enumerate(suggestions)
            ]
        )
        self._menu.highlighted = 0
        self._menu.display = True

    def _close_menu(self) -> None:
        self._menu.display = False
        self.suggestions = []
        self.replace_len = 0
        self._context_line = None

    def _is_fresh(self) -> bool:
        return self._context_line is not None and self.text_before_cursor() == self._context_line

    def hide(self) -> None:
        """Hide the completion menu and invalidate any in-flight async refresh."""
        self._invalidate_pending()
        self._close_menu()

    def close(self) -> None:
        """Cancel background refresh work when the app shuts down."""
        self.hide()

    def accept(self) -> None:
        """Insert the currently highlighted suggestion into the prompt and close the menu."""
        if not self._is_fresh():
            self._close_menu()
            return
        index = self._menu.highlighted
        if index is not None and 0 <= index < len(self.suggestions):
            self._apply(self.suggestions[index])
        self.hide()

    def _apply(self, suggestion: Suggestion) -> None:
        """Replace the active suffix before the cursor with ``suggestion.insert``."""
        lines = self._prompt.text.split("\n")
        row, col = self._prompt.cursor_location
        row = min(max(row, 0), len(lines) - 1)
        line = lines[row]
        col = min(max(col, 0), len(line))
        start = max(0, col - self.replace_len)
        prefix = line[:start] + suggestion.insert
        lines[row] = prefix + line[col:]
        self._prompt.load_text("\n".join(lines))
        self._prompt.move_cursor((row, len(prefix)))
        self.refresh()

    def handle_key(self, key: str) -> bool:
        """Handle navigation and acceptance keys while the completion menu is open."""
        if not self.is_open:
            return False
        if not self._is_fresh():
            self.hide()
            return key == "escape"
        if key == "escape":
            self.hide()
            return True
        if key == "up":
            self._menu.action_cursor_up()
            return True
        if key == "down":
            self._menu.action_cursor_down()
            return True
        if key == "tab":
            self.accept()
            return True
        if key == "enter":
            index = self._menu.highlighted
            if index is not None and 0 <= index < len(self.suggestions):
                if self.suggestions[index].insert != self.text_before_cursor():
                    self.accept()
                    return True
            return False
        return False
