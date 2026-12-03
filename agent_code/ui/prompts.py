"""Prompt request formatting and modal approval/choice controller for the REPL."""

from __future__ import annotations

import queue
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

from rich.text import Text
from textual.widgets import OptionList
from textual.widgets.option_list import Option

from ..output import OutputChunk, Span
from ..runtime import PromptRequest, RuntimeState
from ..theme import style
from .live import LiveArea, cap_preview_lines
from .widgets import QuestionLine


def format_prompt_preview(request: PromptRequest) -> str:
    """Format the approval header and diff/command/plan body shown in the Live area."""
    parts: list[str] = []
    for key in ("header", "body", "detail"):
        value = str(request.get(key) or "").rstrip()
        if value:
            parts.append(value)
    return "\n".join(parts).rstrip() + ("\n" if parts else "")


def format_prompt_question(request: PromptRequest) -> str:
    """Format the single-line question header displayed in ``QuestionLine``."""
    if request.get("type") == "choice":
        question = str(request.get("question") or "Choose:")
        return f" {question}"
    return str(request.get("message") or "Confirm?")


def build_prompt_options(request: PromptRequest) -> tuple[list[tuple[str, str]], int]:
    """Return ``([(hotkey, label), ...], default_index)`` for a confirm or choice request."""
    if request.get("type") == "choice":
        labels = [str(label) for label in (request.get("labels") or [])]
        options = [(str(i), label) for i, label in enumerate(labels, 1)]
        cancel_label = str(request.get("cancel_label") or "Skip / Other")
        options.append(("0", cancel_label))
        default_raw = int(request.get("default", 0))
        default_index = default_raw if 0 <= default_raw < len(labels) else 0
        return options, default_index

    options = [
        ("y", "Yes"),
        ("n", "No"),
        ("a", "Yes, and auto-accept edits"),
    ]
    default_index = 0 if bool(request.get("default", False)) else 1
    return options, default_index


def format_prompt_option(hotkey: str, description: str) -> Text:
    """Format an interactive confirm/choice option with a highlighted shortcut key."""
    if hotkey in ("y", "Y"):
        key_style = style("prompt.key.yes")
    elif hotkey in ("n", "N", "0"):
        key_style = style("prompt.key.no")
    else:
        key_style = style("prompt.key")
    label = Text()
    label.append(f" {hotkey} ", style=key_style)
    label.append(f" {description}", style=style("prompt.option"))
    return label


def format_prompt_answer(request: PromptRequest, answer: str) -> OutputChunk:
    """Format the settled question and user answer for the conversation log."""
    if request.get("type") == "choice":
        question = str(request.get("question") or "Choose")
    else:
        question = str(request.get("message") or "Confirm")
    lower = answer.lower()
    if lower.startswith("yes"):
        answer_role = "prompt.answer.yes"
    elif lower in ("no", "skip"):
        answer_role = "prompt.answer.no"
    else:
        answer_role = "prompt.answer"
    text = f"? {question} → {answer}\n"
    spans = (
        Span("? ", "prompt.question.mark"),
        Span(question, "prompt.question"),
        Span(" → ", "prompt.arrow"),
        Span(answer, answer_role),
        Span("\n"),
    )
    return OutputChunk(text, spans=spans)


@dataclass
class PendingPrompt:
    """Active confirmation or choice request awaiting user input on the UI thread."""

    request: PromptRequest
    result_queue: queue.Queue[Any] | None = None
    was_turn_active: bool = False
    on_resolve: Callable[[int], None] | None = None


class ApprovalController:
    """Manages interactive confirm/choice modal prompts in the REPL."""

    def __init__(
        self,
        state: RuntimeState,
        live: LiveArea,
        question_line: QuestionLine,
        menu: OptionList,
        on_change: Callable[[OutputChunk | None], None],
    ) -> None:
        self._state = state
        self._live = live
        self._question_line = question_line
        self._menu = menu
        self._on_change = on_change
        self.pending: PendingPrompt | None = None

    @property
    def is_active(self) -> bool:
        """Return True while a confirm or choice prompt is awaiting an answer."""
        return self.pending is not None

    def begin(
        self,
        request: PromptRequest,
        result_queue: queue.Queue[Any] | None = None,
        *,
        on_resolve: Callable[[int], None] | None = None,
    ) -> None:
        """Open the interactive option menu and display the question and Live preview."""
        self.pending = PendingPrompt(
            request=request,
            result_queue=result_queue,
            was_turn_active=self._live.turn_active,
            on_resolve=on_resolve,
        )
        preview = format_prompt_preview(request).rstrip().splitlines()
        self._live.pending_preview = cap_preview_lines(preview)
        self._live.turn_active = False

        options, default_idx = build_prompt_options(request)
        self._menu.clear_options()
        self._menu.add_options(
            [
                Option(format_prompt_option(hotkey, label), id=f"prompt-{i}")
                for i, (hotkey, label) in enumerate(options)
            ]
        )
        self._menu.highlighted = default_idx
        self._menu.border_title = (
            "◈ choose option · ↑↓/⏎ select · esc cancel"
            if request.get("type") == "choice"
            else "⛨ approval required · y/n/a or ↑↓/⏎"
        )
        self._menu.display = True
        self._question_line.update(
            Text(format_prompt_question(request), style=style("prompt.question.line"))
        )
        self._on_change(None)

    def resolve(self, option_index: int) -> None:
        """Settle the active prompt with ``option_index`` and restore the UI state."""
        if self.pending is None:
            return
        pending = self.pending
        request = pending.request
        result_queue = pending.result_queue

        if pending.on_resolve is not None:
            self.pending = None
            self._live.pending_preview = []
            self._live.turn_active = pending.was_turn_active
            self._menu.display = False
            self._question_line.update(Text())
            self._on_change(None)
            pending.on_resolve(option_index)
            return

        assert result_queue is not None

        if request.get("type") == "choice":
            labels = [str(label) for label in (request.get("labels") or [])]
            if 0 <= option_index < len(labels):
                result_queue.put(str(option_index + 1))
                answer = labels[option_index]
            else:
                result_queue.put("0")
                answer = "skip"
        elif option_index == 0:
            result_queue.put(True)
            answer = "yes"
        elif option_index == 2:
            self._state.set_permission_mode("acceptEdits")
            result_queue.put(True)
            answer = "yes (accept edits)"
        else:
            result_queue.put(False)
            answer = "no"

        answer_chunk = format_prompt_answer(request, answer)
        self.pending = None
        self._live.pending_preview = []
        self._live.turn_active = pending.was_turn_active
        self._menu.display = False
        self._question_line.update(Text())
        self._on_change(answer_chunk)

    def handle_key(self, key: str) -> bool:
        """Intercept all keys while a confirm/choice prompt is active."""
        if self.pending is None:
            return False
        request = self.pending.request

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

        if request.get("type") == "choice":
            labels = list(request.get("labels") or [])
            if key in ("escape", "0"):
                self.resolve(len(labels))
            elif len(key) == 1 and key.isdigit() and 1 <= int(key) <= len(labels):
                self.resolve(int(key) - 1)
            return True

        if key in ("y", "Y"):
            self.resolve(0)
        elif key in ("n", "N", "escape"):
            self.resolve(1)
        elif key in ("a", "A"):
            self.resolve(2)
        return True
