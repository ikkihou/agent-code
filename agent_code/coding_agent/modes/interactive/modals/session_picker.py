"""Session resume picker modal for the Textual REPL."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from .....presentation import OutputChunk, Span
from ....core.session_manager import Session, format_session_label, list_sessions
from ..transcript.block_log import BlockLog
from .approval import ApprovalController


def open_resume_picker(
    *,
    cwd: Path,
    current_id: str | None,
    approval_ctrl: ApprovalController | None,
    log: BlockLog,
    on_commit: Callable[[OutputChunk], None],
    on_select: Callable[[str], bool],
) -> None:
    """Open an interactive OptionList menu to choose and hot-reload a saved session."""
    summaries = list_sessions(cwd)
    if not summaries:
        notice = "No sessions found."
        on_commit(OutputChunk(notice + "\n", spans=(Span(notice, "help.description"), Span("\n"))))
        return
    if approval_ctrl is None:
        return

    candidates = [
        s
        for s in summaries
        if s.session_id != current_id
        or s.message_count > 0
        or bool((loaded := Session.load_by_id(cwd, s.session_id)) and loaded.transcript_items)
    ] or summaries

    labels = [format_session_label(s, current_id=current_id) for s in candidates]
    default_idx = next(
        (i for i, s in enumerate(candidates) if s.session_id != current_id),
        0,
    )

    def _on_pick(option_index: int) -> None:
        if 0 <= option_index < len(candidates):
            on_select(candidates[option_index].session_id)
        else:
            notice = "Resume cancelled."
            log.append_item(
                OutputChunk(
                    notice + "\n",
                    spans=(Span(notice, "help.description"), Span("\n")),
                )
            )

    approval_ctrl.begin(
        {
            "type": "choice",
            "question": "Select a session to resume:",
            "labels": labels,
            "default": default_idx,
            "cancel_label": "Cancel",
        },
        on_resolve=_on_pick,
    )
