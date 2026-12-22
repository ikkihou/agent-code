"""Session resume picker: async session discovery feeding the shared choice modal."""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

from .....presentation import OutputChunk, Span
from ....core.session_manager import Session, format_session_label, list_sessions
from ..prompts import ChoicePrompt
from .modal_host import PromptModalHost


@dataclass(frozen=True)
class SessionChoice:
    """One selectable session entry shown in the resume picker."""

    session_id: str
    label: str


@dataclass(frozen=True)
class SessionPickerData:
    """Candidate sessions and default highlight for the resume modal."""

    choices: tuple[SessionChoice, ...]
    default_index: int


def load_session_picker_data(cwd: Path, current_id: str | None) -> SessionPickerData | None:
    """Load and filter saved sessions; return None when the workspace has no sessions."""
    summaries = list_sessions(cwd)
    if not summaries:
        return None
    candidates = [
        summary
        for summary in summaries
        if summary.session_id != current_id
        or summary.message_count > 0
        or bool((loaded := Session.load_by_id(cwd, summary.session_id)) and loaded.transcript_items)
    ] or summaries
    labels = [format_session_label(summary, current_id=current_id) for summary in candidates]
    default_idx = next(
        (i for i, summary in enumerate(candidates) if summary.session_id != current_id),
        0,
    )
    choices = tuple(
        SessionChoice(session_id=summary.session_id, label=label)
        for summary, label in zip(candidates, labels, strict=True)
    )
    return SessionPickerData(choices=choices, default_index=default_idx)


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
