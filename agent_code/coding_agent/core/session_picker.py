"""Headless session resume picker data loading."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from .session_manager import Session, format_session_label, list_sessions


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
