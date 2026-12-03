"""Autocomplete source and UI menu controller for the Textual prompt."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from rich.text import Text
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from ..session import format_session_label, list_sessions
from ..slash import SlashRegistry
from ..theme import style
from .completer import FileMentionCompleter, SlashCompleter, Suggestion

if TYPE_CHECKING:
    from .widgets import PromptInput


def format_suggestion_option(suggestion: Suggestion, pad_width: int) -> Text:
    """Format a completion candidate with a left token column and a dimmed meta description."""
    label = Text()
    label.append(suggestion.insert, style=style("completion.insert"))
    if suggestion.meta and suggestion.meta != suggestion.insert:
        gap = max(2, pad_width - len(suggestion.insert) + 2)
        label.append(" " * gap)
        label.append(suggestion.meta, style=style("completion.meta"))
    return label


class CompletionSource:
    """Combines slash command and ``@file`` mention completers for a line of input."""

    def __init__(self, registry: SlashRegistry | None = None, cwd: Path | None = None) -> None:
        self._cwd = cwd
        self._slash = SlashCompleter(registry)
        self._mention = FileMentionCompleter(cwd) if cwd is not None else None

    def _resume_suggestions(self, prefix: str) -> list[Suggestion]:
        """Return session ID completion suggestions for ``/resume <prefix>``."""
        if self._cwd is None:
            return []
        needle = prefix.casefold()
        hits: list[Suggestion] = []
        for summary in list_sessions(self._cwd):
            if summary.session_id.casefold().startswith(needle):
                hits.append(
                    Suggestion(
                        insert=f"/resume {summary.session_id}",
                        display=summary.session_id,
                        meta=format_session_label(summary),
                    )
                )
        return hits

    def suggestions(self, line: str) -> tuple[list[Suggestion], int]:
        """Return ``(suggestions, replace_len)`` for the active word at the end of ``line``."""
        if line.startswith("/") and not any(ch.isspace() for ch in line):
            return list(self._slash.suggestions(line)), len(line)
        if line.startswith("/resume "):
            arg = line[len("/resume ") :]
            if not any(ch.isspace() for ch in arg):
                resume_hits = self._resume_suggestions(arg)
                if resume_hits:
                    return resume_hits, len(line)
        if self._mention is not None:
            mentions = list(self._mention.suggestions(line))
            if mentions:
                index = line.rfind("@")
                return mentions, len(line) - index
        return [], 0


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

    def refresh(self) -> None:
        """Recompute suggestions for the cursor line and update the OptionList menu."""
        line = self.text_before_cursor()
        suggestions, replace_len = self.source.suggestions(line)
        self.suggestions = suggestions
        self.replace_len = replace_len
        if not suggestions or any(s.insert == line for s in suggestions):
            self.hide()
            return

        pad_width = max((len(s.insert) for s in suggestions), default=0)
        self._menu.clear_options()
        self._menu.add_options(
            [
                Option(format_suggestion_option(s, pad_width), id=str(i))
                for i, s in enumerate(suggestions)
            ]
        )
        self._menu.border_title = (
            "󰆍 slash commands · 󰌒/󰌑 accept · esc close"
            if line.startswith("/")
            else "󰈔 file mentions · 󰌒/󰌑 accept · esc close"
        )
        self._menu.highlighted = 0
        self._menu.display = True

    def hide(self) -> None:
        """Hide the completion menu and clear active suggestions."""
        self._menu.display = False
        self.suggestions = []
        self.replace_len = 0

    def accept(self) -> None:
        """Insert the currently highlighted suggestion into the prompt and close the menu."""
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
