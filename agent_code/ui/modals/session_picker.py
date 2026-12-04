"""Session resume picker modal and hot-reload logic for the Textual REPL."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from ...context import estimate_messages_tokens
from ...output import OutputChunk, Span
from ...runtime import PERMISSION_MODES, RuntimeState
from ...session import Session, format_session_label, list_sessions
from ..transcript.block_log import BlockLog
from ..transcript.sink import TranscriptSink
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
    if approval_ctrl is None:
        return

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


def switch_session(
    *,
    cwd: Path,
    session_id: str,
    state: RuntimeState,
    log: BlockLog,
    banner: OutputChunk | None,
    approval_ctrl: ApprovalController | None,
    on_commit: Callable[[OutputChunk], None],
    on_session_changed: Callable[[Session], None] | None,
    notice: str = "",
) -> tuple[Session, TranscriptSink] | None:
    """Load ``session_id``, sync runtime state and preferences, and replay history into ``log``."""
    session = Session.resolve(cwd, session_id)
    if session is None:
        on_commit(OutputChunk(f"Session not found: {session_id}\n"))
        return None

    saved = session.preferences
    if saved is not None:
        mode = saved.get("permission_mode")
        if mode in PERMISSION_MODES:
            state.permission_mode = mode
        model = saved.get("model")
        if model:
            state.model = model

    state.on_preferences_changed = lambda: session.save_preferences(
        permission_mode=state.permission_mode,
        model=state.model,
    )
    session.save_preferences(
        permission_mode=state.permission_mode,
        model=state.model,
    )

    if state.context_budget is not None:
        state.context_budget.reset_all(estimate_messages_tokens(session.history))

    state.clear_todos()
    if on_session_changed is not None:
        on_session_changed(session)

    transcript = TranscriptSink()
    if approval_ctrl is not None:
        approval_ctrl._live = transcript.live

    log.clear_blocks()
    if banner is not None:
        log.append_item(banner)
    for item in session.replay_items():
        log.append_item(item)
    if notice:
        log.append_item(OutputChunk(notice + "\n"))
    else:
        message = f"Resumed session {session.session_id}"
        log.append_item(
            OutputChunk(
                message + "\n",
                spans=(Span(message, "help.description"), Span("\n")),
            )
        )
    return session, transcript
