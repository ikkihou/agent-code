"""Session resume picker: async discovery feeding the shared choice modal."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path

from agent_code.coding_agent import load_session_picker_data
from agent_code.presentation import OutputChunk, Span

from ..prompts import ChoicePrompt
from .modal_host import PromptModalHost


def _notice(message: str) -> OutputChunk:
    return OutputChunk(message + "\n", spans=(Span(message, "help.description"), Span("\n")))


async def open_session_picker(
    *,
    cwd: Path,
    current_id: str | None,
    modal: PromptModalHost,
    on_select: Callable[[str], object],
    on_notice: Callable[[OutputChunk], None],
    is_busy: Callable[[], bool] | None = None,
) -> None:
    """Discover sessions off the UI thread and open the choice modal on completion."""
    data = await asyncio.to_thread(load_session_picker_data, cwd, current_id)
    if is_busy is not None and is_busy():
        on_notice(_notice("Cannot /resume while a turn is running."))
        return
    if data is None:
        on_notice(_notice("No sessions found."))
        return
    if modal.is_active:
        on_notice(_notice("Cannot open session picker while another prompt is active."))
        return

    def _on_pick(option_index: int) -> None:
        if 0 <= option_index < len(data.choices):
            on_select(data.choices[option_index].session_id)
        else:
            on_notice(_notice("Resume cancelled."))

    token = modal.begin(
        ChoicePrompt(
            question="Select a session to resume:",
            labels=tuple(choice.label for choice in data.choices),
            default=data.default_index,
            cancel_label="Cancel",
        ),
        on_resolve=_on_pick,
    )
    if token is None:
        on_notice(_notice("Cannot open session picker while another prompt is active."))
