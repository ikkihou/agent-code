"""Multiline prompt editor widget with history recall, key routing, and paste handling."""

from __future__ import annotations

from collections.abc import Callable

from textual.binding import Binding
from textual.events import Blur, Focus, Key, Paste
from textual.message import Message
from textual.widgets import TextArea

from .paste import PasteCache, is_oversized_paste

_MODE_CLASSES: dict[str, str] = {
    "default": "mode-default",
    "plan": "mode-plan",
    "fullAccess": "mode-full",
}

_MODE_TITLES: dict[str, str] = {
    "default": " prompt · default",
    "plan": " prompt · plan mode",
    "fullAccess": " prompt · full access",
}

_MODE_PLACEHOLDERS: dict[str, str] = {
    "default": "Ask anything · @file to mention · / for commands",
    "plan": "Plan mode (read-only exploration) · describe what to architect...",
    "fullAccess": "Full access (auto-approving tools) · @file to mention · / for commands",
}

_PROMPT_SUBTITLE = "󰌑 send · 󰌑 newline · ↑↓ history"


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
            placeholder=_MODE_PLACEHOLDERS["default"],
            name=name,
            id=id,
            classes=classes,
            disabled=disabled,
        )
        self.border_title = _MODE_TITLES["default"]
        self.border_subtitle = _PROMPT_SUBTITLE
        self.completion_handler: Callable[[str], bool] | None = None
        self.prompt_key_handler: Callable[[str], bool] | None = None
        self.paste_cache: PasteCache | None = None
        self._mode_class: str | None = None
        self._history: list[str] = []
        self._history_index: int | None = None
        self._draft: str = ""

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
        """Update the CSS border class, border title, and placeholder for the permission mode."""
        new_class = _MODE_CLASSES.get(mode, "mode-default")
        self.border_title = _MODE_TITLES.get(mode, _MODE_TITLES["default"])
        self.placeholder = _MODE_PLACEHOLDERS.get(mode, _MODE_PLACEHOLDERS["default"])
        if self._mode_class == new_class:
            return
        if self._mode_class is not None:
            self.remove_class(self._mode_class)
        self.add_class(new_class)
        self._mode_class = new_class

    async def _on_key(self, event: Key) -> None:
        """Route keys through modal prompt, completion, history recall, submit, or newline."""
        key = event.key
        if self.prompt_key_handler is not None and self.prompt_key_handler(key):
            event.stop()
            event.prevent_default()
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
        """Replace oversized bracketed pastes with a compact placeholder token."""
        if self.paste_cache is not None and is_oversized_paste(event.text):
            event.stop()
            event.prevent_default()
            if self.read_only:
                return
            token = self.paste_cache.register(event.text)
            if result := self._replace_via_keyboard(token, *self.selection):
                self.move_cursor(result.end_location)
                self.focus()
            return
        await super()._on_paste(event)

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
