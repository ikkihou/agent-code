"""Multiline prompt editor widget with history recall, key routing, and paste handling."""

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

from .....presentation import style
from .paste import PASTE_TOKEN_RE, PasteCache, is_oversized_paste, normalize_newlines

_MODE_CLASSES: dict[str, str] = {
    "default": "mode-default",
    "plan": "mode-plan",
    "fullAccess": "mode-full",
}

# Terminals without working bracketed-paste support (notably Windows ConPTY) deliver
# a paste as a rapid stream of ordinary key events instead of one Paste event. Keys
# arriving closer together than this are treated as one pasted burst.
_PASTE_BURST_GAP_S = 0.02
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
        self.completion_handler: Callable[[str], bool] | None = None
        self.prompt_key_handler: Callable[[str], bool] | None = None
        self.paste_cache: PasteCache | None = None
        self._mode_class: str | None = None
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft: str = ""
        self._last_key_time = 0.0
        self._last_key_start: tuple[int, int] | None = None
        self._last_key_end: tuple[int, int] | None = None
        self._last_key_char = ""
        self._burst_active = False
        self._burst_start: tuple[int, int] | None = None
        self._burst_text = ""
        self._burst_skip_lf = False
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
        self._clear_last_key()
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
        self._clear_last_key()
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
        cleaned = text.strip()
        if cleaned and (not self._history or self._history[-1] != cleaned):
            self._history.append(cleaned)
        self._history_index = None
        self._draft = ""

    def _load_history_entry(self, text: str) -> None:
        """Load ``text`` into the editor and move the cursor to the end."""
        self.load_text(text)
        lines = text.split("\n")
        self.move_cursor((len(lines) - 1, len(lines[-1])))

    def _recall_previous_history(self) -> bool:
        """Recall the previous submitted prompt when on the first line; return True if handled."""
        if not self._history or self.cursor_location[0] != 0:
            return False
        if self._history_index is None:
            self._draft = self.text
            self._history_index = len(self._history) - 1
        elif self._history_index > 0:
            self._history_index -= 1
        self._load_history_entry(self._history[self._history_index])
        return True

    def _recall_next_history(self) -> bool:
        """Recall the next submitted prompt or unsubmitted draft when on the last line."""
        if self._history_index is None or self.cursor_location[0] < self.document.line_count - 1:
            return False
        if self._history_index < len(self._history) - 1:
            self._history_index += 1
            self._load_history_entry(self._history[self._history_index])
        else:
            self._history_index = None
            self._load_history_entry(self._draft)
        return True

    def set_permission_mode(self, mode: str) -> None:
        """Track the permission mode CSS class on the prompt widget."""
        new_class = _MODE_CLASSES.get(mode, "mode-default")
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

    def _clear_last_key(self) -> None:
        self._last_key_time = 0.0
        self._last_key_start = None
        self._last_key_end = None
        self._last_key_char = ""

    def _in_paste_burst(self, now: float) -> bool:
        return self._burst_active or (
            self._last_key_start is not None and now - self._last_key_time <= _PASTE_BURST_GAP_S
        )

    def _append_burst_raw(self, raw: str) -> None:
        if raw == "\n":
            if self._burst_skip_lf:
                self._burst_skip_lf = False
                return
            self._burst_text += "\n"
        elif raw == "\r":
            self._burst_text += "\n"
            self._burst_skip_lf = True
        else:
            self._burst_text += raw
            self._burst_skip_lf = False

    def _schedule_burst_flush(self) -> None:
        if self._burst_timer is not None:
            self._burst_timer.stop()
        self._burst_timer = self.set_timer(_PASTE_BURST_GAP_S, self._finish_paste_burst)

    def _start_burst_from_last_key(self) -> bool:
        start = self._last_key_start
        end = self._last_key_end
        previous = self._last_key_char
        self._clear_last_key()
        if start is None or end is None or not previous:
            return False
        if not self._replace_via_keyboard("", start, end):
            return False
        self.move_cursor(start)
        self._burst_active = True
        self._burst_start = start
        self._burst_text = previous
        self._burst_skip_lf = False
        return True

    def _handle_text_key(self, event: Key, raw: str) -> bool:
        """Handle text input, batching rapid key streams into paste insertions."""
        now = time.monotonic()
        if raw == "\x00":
            if self._burst_active:
                self._schedule_burst_flush()
            event.stop()
            event.prevent_default()
            return True

        burst_continuation = self._in_paste_burst(now)
        if not burst_continuation:
            if raw in ("\r", "\n", "\t"):
                self._clear_last_key()
                return False
            self._restart_blink()
            start = self.cursor_location
            if result := self._replace_via_keyboard(raw, *self.selection):
                self.move_cursor(result.end_location)
                self._last_key_time = now
                self._last_key_start = start
                self._last_key_end = result.end_location
                self._last_key_char = raw
            event.stop()
            event.prevent_default()
            return True

        if not self._burst_active and not self._start_burst_from_last_key():
            return False
        self._append_burst_raw(raw)
        self._schedule_burst_flush()
        event.stop()
        event.prevent_default()
        return True

    def _finish_paste_burst(self) -> None:
        """Insert the accumulated pasted burst, placeholdering it when oversized."""
        timer = self._burst_timer
        self._burst_timer = None
        if timer is not None:
            timer.stop()
        if not self._burst_active:
            return
        text = self._burst_text
        start = self._burst_start
        self._burst_active = False
        self._burst_start = None
        self._burst_text = ""
        self._burst_skip_lf = False
        if start is None or not text:
            return
        if self.paste_cache is not None and is_oversized_paste(text):
            text = self.paste_cache.register(text)
        if result := self._replace_via_keyboard(text, start, start):
            self.move_cursor(result.end_location)
            self.focus()

    async def _on_key(self, event: Key) -> None:
        """Route keys through modal prompt, completion, history recall, submit, or newline."""
        key = event.key
        raw = self._text_key_raw(event)
        if self._burst_active and raw is None:
            self._finish_paste_burst()
        if raw is None:
            self._clear_last_key()
        if self.prompt_key_handler is not None and self.prompt_key_handler(key):
            event.stop()
            event.prevent_default()
            return
        if raw is not None and self._handle_text_key(event, raw):
            return
        if (
            self.completion_handler is not None
            and key in ("up", "down", "tab", "escape", "enter")
            and self.completion_handler(key)
        ):
            event.stop()
            event.prevent_default()
            return
        if key == "up" and self._recall_previous_history():
            event.stop()
            event.prevent_default()
            return
        if key == "down" and self._recall_next_history():
            event.stop()
            event.prevent_default()
            return
        if key == "enter":
            event.stop()
            event.prevent_default()
            self.post_message(self.Submitted(self.text))
            return
        if key == "ctrl+j":
            event.stop()
            event.prevent_default()
            steer = getattr(self.app, "action_steer_queued", None)
            if steer is not None:
                steer()
            return
        if key == "tab":
            # Swallow Tab so Textual's Screen-level `tab -> focus_next` binding
            # doesn't move focus out of the prompt. When the completion menu is
            # open, the completion handler above consumes Tab to accept the
            # suggestion before reaching this branch.
            event.stop()
            event.prevent_default()
            return
        if key in ("alt+enter", "shift+enter"):
            event.stop()
            event.prevent_default()
            self.insert("\n")
            return
        await super()._on_key(event)

    async def _on_paste(self, event: Paste) -> None:
        """Insert pasted text, replacing oversized pastes with a compact placeholder token."""
        self._finish_paste_burst()
        event.stop()
        event.prevent_default()
        self._insert_paste(event.text)

    def action_paste(self) -> None:
        """Replace oversized clipboard pastes with a compact placeholder token."""
        self._finish_paste_burst()
        self._insert_paste(self.app.clipboard)

    def _insert_paste(self, text: str) -> None:
        """Insert ``text``, replacing oversized pastes with a cached placeholder token."""
        self._clear_last_key()
        if self.read_only:
            return
        text = normalize_newlines(text)
        if self.paste_cache is not None and is_oversized_paste(text):
            text = self.paste_cache.register(text)
        if result := self._replace_via_keyboard(text, *self.selection):
            self.move_cursor(result.end_location)
            self.focus()

    def _on_focus(self, event: Focus) -> None:
        super()._on_focus(event)
        _sync_terminal_cursor(self, True)

    def _on_blur(self, event: Blur) -> None:
        super()._on_blur(event)
        _sync_terminal_cursor(self, False)

    def action_abort_input(self) -> None:
        """Post an Abort message when Ctrl+C is pressed."""
        self.post_message(self.Abort())


def _sync_terminal_cursor(widget: TextArea, visible: bool) -> None:
    """Show or hide the terminal hardware cursor for IME composition window anchoring."""
    set_cursor = getattr(widget.app, "set_terminal_cursor", None)
    if set_cursor is not None:
        set_cursor(visible)
