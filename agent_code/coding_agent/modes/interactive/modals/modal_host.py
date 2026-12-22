"""Single OptionList modal host for confirm/choice prompts (no LiveArea mutation)."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass

from rich.text import Text
from textual.widgets import OptionList, Static
from textual.widgets.option_list import Option

from ..prompts import (
    ChoicePrompt,
    PromptLike,
    PromptModel,
    build_prompt_options,
    format_prompt_option,
    format_prompt_question,
    parse_prompt_request,
    prompt_preview_lines,
)


@dataclass
class PendingPrompt:
    """Active confirmation or choice request awaiting user input on the UI thread."""

    model: PromptModel
    on_resolve: Callable[[int], None]
    token: int


class PromptModalHost:
    """Owns the prompt OptionList menu and routes modal input to a typed prompt model."""

    def __init__(
        self,
        question_line: Static,
        menu: OptionList,
        on_change: Callable[[], None],
    ) -> None:
        self._question_line = question_line
        self._menu = menu
        self._on_change = on_change
        self.pending: PendingPrompt | None = None
        self._next_token = 0
        self._idle = asyncio.Event()
        self._idle.set()

    @property
    def is_active(self) -> bool:
        """Return True while a confirm or choice prompt is awaiting an answer."""
        return self.pending is not None

    @property
    def preview_lines(self) -> list[str]:
        """Return the Live-area preview lines for the active prompt, if any."""
        if self.pending is None:
            return []
        return prompt_preview_lines(self.pending.model)

    async def wait_idle(self) -> None:
        """Wait until no modal prompt is active."""
        await self._idle.wait()

    def begin(
        self,
        request: PromptLike,
        *,
        on_resolve: Callable[[int], None],
    ) -> int | None:
        """Open the modal and return its ownership token, or None if one is active."""
        if self.pending is not None:
            return None
        model = parse_prompt_request(request)
        self._next_token += 1
        token = self._next_token
        self.pending = PendingPrompt(model=model, on_resolve=on_resolve, token=token)
        self._idle.clear()

        options, default_idx = build_prompt_options(model)
        self._menu.clear_options()
        self._menu.add_options(
            [
                Option(format_prompt_option(hotkey, label), id=f"prompt-{i}")
                for i, (hotkey, label) in enumerate(options)
            ]
        )
        self._menu.highlighted = default_idx
        self._menu.display = True
        self._question_line.update(Text(format_prompt_question(model)))
        self._on_change()
        return token

    def _clear_ui(self) -> None:
        self._menu.display = False
        self._question_line.update(Text())

    def resolve(self, option_index: int) -> None:
        """Settle the active prompt with ``option_index`` and restore the UI state."""
        pending = self.pending
        if pending is None:
            return
        self.pending = None
        self._idle.set()
        self._clear_ui()
        self._on_change()
        pending.on_resolve(option_index)

    def cancel(self, token: int | None = None) -> bool:
        """Dismiss the active prompt (only when ``token`` matches) without resolving."""
        pending = self.pending
        if pending is None:
            return False
        if token is not None and pending.token != token:
            return False
        self.pending = None
        self._idle.set()
        self._clear_ui()
        self._on_change()
        return True

    def handle_key(self, key: str) -> bool:
        """Intercept all keys while a confirm/choice prompt is active."""
        if self.pending is None:
            return False
        model = self.pending.model

        if key in ("up", "k"):
            self._menu.action_cursor_up()
            return True
        if key in ("down", "j"):
            self._menu.action_cursor_down()
            return True
        if key == "enter":
            highlighted = self._menu.highlighted
            self.resolve(0 if highlighted is None else highlighted)
            return True

        if isinstance(model, ChoicePrompt):
            labels = model.labels
            if key in ("escape", "0"):
                self.resolve(len(labels))
            elif len(key) == 1 and key.isdigit() and 1 <= int(key) <= len(labels):
                self.resolve(int(key) - 1)
            return True

        if key in ("y", "Y"):
            self.resolve(0)
        elif key in ("n", "N", "escape"):
            self.resolve(1)
        return True


__all__ = ["PendingPrompt", "PromptModalHost"]
