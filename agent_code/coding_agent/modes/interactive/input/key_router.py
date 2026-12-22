"""Explicit key precedence router for the prompt input and its overlays."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from .prompt import PromptInput


class ModalKeyHandler(Protocol):
    """Modal overlay that can capture every key before text editing runs."""

    @property
    def is_active(self) -> bool: ...

    def handle_key(self, key: str) -> bool: ...


class CompletionKeyHandler(Protocol):
    """Completion menu controller that consumes navigation/acceptance keys."""

    def handle_key(self, key: str) -> bool: ...


class PromptKeyRouter:
    """Single key precedence path: modal -> completion -> history -> submit/newline."""

    def __init__(
        self,
        prompt: PromptInput,
        *,
        modal: ModalKeyHandler | None = None,
        completion: CompletionKeyHandler | None = None,
        on_steer: Callable[[], object] | None = None,
    ) -> None:
        self._prompt = prompt
        self._modal = modal
        self._completion = completion
        self._on_steer = on_steer

    def intercept_before_text(self, key: str) -> bool:
        """Let an active modal capture ``key`` before any text insertion."""
        if self._modal is None or not self._modal.is_active:
            return False
        return self._modal.handle_key(key)

    def handle_key(self, key: str) -> bool:
        """Handle non-text navigation/submit keys; return True when consumed."""
        prompt = self._prompt
        if (
            self._completion is not None
            and key in ("up", "down", "tab", "escape", "enter")
            and self._completion.handle_key(key)
        ):
            return True
        if key == "up" and prompt.recall_previous_history():
            return True
        if key == "down" and prompt.recall_next_history():
            return True
        if key == "enter":
            prompt.post_message(prompt.Submitted(prompt.text))
            return True
        if key == "ctrl+j":
            if self._on_steer is not None:
                self._on_steer()
            return True
        if key == "tab":
            # Swallow Tab so Textual's Screen-level `tab -> focus_next` binding does not
            # move focus out of the prompt. Completion above consumes Tab when open.
            return True
        if key in ("alt+enter", "shift+enter"):
            prompt.insert("\n")
            return True
        return False
