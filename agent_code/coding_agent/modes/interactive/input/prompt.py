"""Multiline prompt editor widget with paste handling and explicit key routing."""

from __future__ import annotations

import time
from collections.abc import Callable

from rich.style import Style
from textual.binding import Binding
from textual.events import Blur, Focus, Key, Paste
from textual.message import Message
from textual.timer import Timer
from textual.widgets import TextArea
from textual.widgets.text_area import TextAreaTheme

from agent_code.presentation import style

from ..modes import permission_mode_view
from .history import PromptHistory
from .key_router import PromptKeyRouter
from .paste import PASTE_TOKEN_RE, PasteCache, is_oversized_paste, normalize_newlines
from .paste_burst import PASTE_BURST_GAP_S, PasteBurst

_PASTE_TOKEN_HIGHLIGHT = "paste.token"
_PROMPT_THEME_NAME = "agent-code-prompt"


def _build_prompt_theme() -> TextAreaTheme:
    css_theme = TextAreaTheme.get_builtin_theme("css")
    syntax_styles = dict(css_theme.syntax_styles) if css_theme is not None else {}
    syntax_styles[_PASTE_TOKEN_HIGHLIGHT] = Style.parse(style("prompt.token"))
    return TextAreaTheme(name=_PROMPT_THEME_NAME, syntax_styles=syntax_styles)


_PROMPT_THEME = _build_prompt_theme()


class PromptInput(TextArea):
    """Multiline prompt editor (Enter submits, Alt+Enter/Shift+Enter inserts newline)."""

    BINDINGS = [
        Binding("ctrl+c", "abort_input", "abort turn", priority=True, show=False),
    ]

    class Submitted(Message):
        """Posted when the user presses Enter to submit the current prompt."""

        def __init__(self, text: str) -> None:
            self.text = text
            super().__init__()

    class Abort(Message):
        """Posted when the user presses Ctrl+C inside the input box."""

    def __init__(
        self,
        *,
        name: str | None = None,
        id: str | None = None,
        classes: str | None = None,
        disabled: bool = False,
        history: PromptHistory | None = None,
    ) -> None:
        super().__init__(
            soft_wrap=True,
            show_line_numbers=False,
            highlight_cursor_line=False,
            tab_behavior="focus",
            name=name,
            id=id,
            classes=classes,
            disabled=disabled,
        )
        self.register_theme(_PROMPT_THEME)
        self.theme = _PROMPT_THEME_NAME
        self.cursor_blink = False
        self.key_router: PromptKeyRouter | None = None
        self.paste_cache: PasteCache | None = None
        self.cursor_visibility_handler: Callable[[bool], None] | None = None
        self.input_blocked: Callable[[], bool] | None = None
        self.prompt_history = history or PromptHistory()
        self._mode_class: str | None = None
        self._paste_burst = PasteBurst()
        self._burst_timer: Timer | None = None

    def _build_highlight_map(self) -> None:
        """Highlight cached paste tokens in the rendered prompt text."""
        super()._build_highlight_map()
        highlights = self._highlights
        for row, line in enumerate(self.text.split("\n")):
            for match in PASTE_TOKEN_RE.finditer(line):
                start = len(line[: match.start()].encode("utf-8"))
                end = len(line[: match.end()].encode("utf-8"))
                highlights[row].append((start, end, _PASTE_TOKEN_HIGHLIGHT))

    def _paste_token_delete_span(
        self, location: tuple[int, int], *, backward: bool
    ) -> tuple[tuple[int, int], tuple[int, int]] | None:
        """Return the full token range if a delete action touches a paste token."""
        row, column = location
        lines = self.text.split("\n")
        if not 0 <= row < len(lines):
            return None
        for match in PASTE_TOKEN_RE.finditer(lines[row]):
            start, end = match.span()
            touches = start < column <= end if backward else start <= column < end
            if touches:
                return (row, start), (row, end)
        return None

    def action_delete_left(self) -> None:
        """Delete a paste token atomically when backspacing over any part of it."""
        self._finish_paste_burst()
        self._paste_burst.clear_last_key()
        if self.read_only:
            return
        if self.selection.is_empty:
            span = self._paste_token_delete_span(self.cursor_location, backward=True)
            if span is not None:
                self._delete_via_keyboard(*span)
                return
        super().action_delete_left()

    def action_delete_right(self) -> None:
        """Delete a paste token atomically when deleting forward over any part of it."""
        self._finish_paste_burst()
        self._paste_burst.clear_last_key()
        if self.read_only:
            return
        if self.selection.is_empty:
            span = self._paste_token_delete_span(self.cursor_location, backward=False)
            if span is not None:
                self._delete_via_keyboard(*span)
                return
        super().action_delete_right()

    def record_history(self, text: str) -> None:
        """Append a non-empty submitted prompt to session recall history."""
        self.prompt_history.record(text)

    def _load_history_entry(self, text: str) -> None:
        """Load ``text`` into the editor and move the cursor to the end."""
        self.load_text(text)
        lines = text.split("\n")
        self.move_cursor((len(lines) - 1, len(lines[-1])))

    def recall_previous_history(self) -> bool:
        """Recall the previous prompt when on the first line; return True if handled."""
        if self.cursor_location[0] != 0:
            return False
        entry = self.prompt_history.previous(self.text)
        if entry is None:
            return False
        self._load_history_entry(entry)
        return True

    def recall_next_history(self) -> bool:
        """Recall the next prompt or draft when on the last line; return True if handled."""
        if self.cursor_location[0] < self.document.line_count - 1:
            return False
        entry = self.prompt_history.next()
        if entry is None:
            return False
        self._load_history_entry(entry)
        return True

    def set_permission_mode(self, mode: str) -> None:
        """Track the permission mode CSS class on the prompt widget."""
        new_class = permission_mode_view(mode).prompt_class
        if self._mode_class == new_class:
            return
        if self._mode_class is not None:
            self.remove_class(self._mode_class)
        self.add_class(new_class)
        self._mode_class = new_class

    @staticmethod
    def _text_key_raw(event: Key) -> str | None:
        """Return the raw character inserted by ``event``, or None for non-text keys."""
        if event.key == "enter":
            return "\r"
        if event.key == "ctrl+j" or event.character == "\n":
            return "\n"
        if event.key == "tab" or event.character == "\t":
            return "\t"
        if event.key == "ctrl+@" or event.character == "\x00":
            return "\x00"
        if event.is_printable and event.character:
            return event.character
        return None

    def _schedule_burst_flush(self) -> None:
        if self._burst_timer is not None:
            self._burst_timer.stop()
        self._burst_timer = self.set_timer(PASTE_BURST_GAP_S, self._finish_paste_burst)

    def _handle_text_key(self, event: Key, raw: str) -> bool:
        """Handle text input, batching rapid key streams into paste insertions."""
        now = time.monotonic()
        if raw == "\x00":
            if self._paste_burst.is_active:
                self._schedule_burst_flush()
            event.stop()
            event.prevent_default()
            return True

        burst_continuation = self._paste_burst.is_in_burst(now)
        if not burst_continuation:
            if raw in ("\r", "\n", "\t"):
                self._paste_burst.clear_last_key()
                return False
            self._restart_blink()
            start = self.cursor_location
            if result := self._replace_via_keyboard(raw, *self.selection):
                self.move_cursor(result.end_location)
                self._paste_burst.remember_key(now, start, result.end_location, raw)
            event.stop()
            event.prevent_default()
            return True

        if not self._paste_burst.is_active:
            last = self._paste_burst.take_last_key()
            if last is None or not last.char:
                return False
            if not self._replace_via_keyboard("", last.start, last.end):
                return False
            self.move_cursor(last.start)
            self._paste_burst.begin_from_last_key(last)
        self._paste_burst.append_raw(raw)
        self._schedule_burst_flush()
        event.stop()
        event.prevent_default()
        return True

    def cancel_paste_burst(self) -> None:
        """Discard any pending paste burst without inserting it into the editor."""
        timer = self._burst_timer
        self._burst_timer = None
        if timer is not None:
            timer.stop()
        self._paste_burst.take()
        self._paste_burst.clear_last_key()

    def _finish_paste_burst(self) -> None:
        """Insert the accumulated pasted burst, placeholdering it when oversized."""
        timer = self._burst_timer
        self._burst_timer = None
        if timer is not None:
            timer.stop()
        if self.input_blocked is not None and self.input_blocked():
            self._paste_burst.take()
            self._paste_burst.clear_last_key()
            return
        taken = self._paste_burst.take()
        if taken is None:
            return
        start, text = taken
        if self.paste_cache is not None and is_oversized_paste(text):
            text = self.paste_cache.register(text)
        if result := self._replace_via_keyboard(text, start, start):
            self.move_cursor(result.end_location)
            self.focus()

    async def _on_key(self, event: Key) -> None:
        """Route keys through modal, paste burst, key router, or TextArea editing."""
        key = event.key
        raw = self._text_key_raw(event)
        if self._paste_burst.is_active and raw is None:
            self._finish_paste_burst()
        if raw is None:
            self._paste_burst.clear_last_key()
        router = self.key_router
        if router is not None and router.intercept_before_text(key):
            event.stop()
            event.prevent_default()
            return
        if raw is not None and self._handle_text_key(event, raw):
            return
        if router is not None and router.handle_key(key):
            event.stop()
            event.prevent_default()
            return
        await super()._on_key(event)

    async def _on_paste(self, event: Paste) -> None:
        """Insert pasted text, replacing oversized pastes with a compact placeholder token."""
        event.stop()
        event.prevent_default()
        if self.input_blocked is not None and self.input_blocked():
            return
        self._finish_paste_burst()
        self._insert_paste(event.text)

    def action_paste(self) -> None:
        """Replace oversized clipboard pastes with a compact placeholder token."""
        if self.input_blocked is not None and self.input_blocked():
            return
        self._finish_paste_burst()
        self._insert_paste(self.app.clipboard)

    def _insert_paste(self, text: str) -> None:
        """Insert ``text``, replacing oversized pastes with a cached placeholder token."""
        self._paste_burst.clear_last_key()
        if self.read_only:
            return
        if self.input_blocked is not None and self.input_blocked():
            return
        text = normalize_newlines(text)
        if self.paste_cache is not None and is_oversized_paste(text):
            text = self.paste_cache.register(text)
        if result := self._replace_via_keyboard(text, *self.selection):
            self.move_cursor(result.end_location)
            self.focus()

    def _on_focus(self, event: Focus) -> None:
        super()._on_focus(event)
        if self.cursor_visibility_handler is not None:
            self.cursor_visibility_handler(True)

    def _on_blur(self, event: Blur) -> None:
        super()._on_blur(event)
        if self.cursor_visibility_handler is not None:
            self.cursor_visibility_handler(False)

    def action_abort_input(self) -> None:
        """Post an Abort message when Ctrl+C is pressed."""
        self.post_message(self.Abort())
