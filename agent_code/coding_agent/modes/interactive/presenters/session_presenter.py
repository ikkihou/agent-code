"""Owns the headless TranscriptSink, LiveArea, and transcript view lifecycle."""

from __future__ import annotations

from copy import copy

from rich.text import Text

from agent_code.coding_agent import AgentSession, SessionSwitched
from agent_code.presentation import (
    LiveArea,
    OutputChunk,
    TranscriptItem,
    TranscriptSink,
    WireEvent,
    render_live,
)

from ..transcript.block_log import BlockLog
from ..transcript.presenter import TranscriptView


class SessionPresenter:
    """Single owner of the conversation state machine and live viewport composition.

    ``TranscriptSink`` and its ``LiveArea`` are only mutated here. Modal previews and
    queued/steering prompts are layered as snapshot overrides when rendering, so no
    other widget or controller writes into ``LiveArea``.
    """

    def __init__(
        self,
        agent_session: AgentSession,
        *,
        initial_items: list[TranscriptItem] | None = None,
        banner: OutputChunk | None = None,
    ) -> None:
        self._agent_session = agent_session
        self._banner = banner
        self._initial_items: list[TranscriptItem] = list(initial_items or [])
        self._sink = TranscriptSink()
        self._view: TranscriptView | None = None
        self._prompt_preview: list[str] | None = None
        self._queued_prompts: list[str] = []
        self._steering_prompts: list[str] = []

    def live_snapshot(self) -> LiveArea:
        """Return an isolated snapshot of the composed live viewport state."""
        live = self._sink.live
        snapshot = copy(live)
        snapshot.open_paragraph = list(live.open_paragraph)
        snapshot.pending_preview = list(live.pending_preview)
        snapshot.queued_prompts = list(self._queued_prompts)
        snapshot.steering_prompts = list(self._steering_prompts)
        if self._prompt_preview is not None:
            snapshot.pending_preview = list(self._prompt_preview)
            snapshot.turn_active = False
        return snapshot

    @property
    def live(self) -> LiveArea:
        """Return an isolated snapshot of live state; mutating it never affects the UI."""
        return self.live_snapshot()

    @property
    def transcript_view(self) -> TranscriptView | None:
        """Return the attached block presenter, if the log widget is mounted."""
        return self._view

    def attach_log(self, log: BlockLog) -> None:
        """Attach the mounted conversation log and create its block presenter."""
        self._view = TranscriptView(log)

    def replay_initial(self) -> None:
        """Mount the startup banner and resumed transcript without re-persisting them."""
        if self._view is None or not self._initial_items:
            return
        for item in self._initial_items:
            self._view.append_item(item)
        self._initial_items.clear()

    def handle_batch(self, events: list[WireEvent]) -> None:
        """Fold a wire batch through TranscriptSink and update log/streaming widgets."""
        items = self._sink.handle_batch(events)
        for item in items:
            self.commit_item(item)
        if self._view is not None:
            self._view.update_streaming_text(self._sink.live.streaming_text())

    def commit_item(self, item: TranscriptItem) -> None:
        """Persist ``item`` to the session sidecar and mount it into the conversation log."""
        self._agent_session.record_transcript(item)
        if self._view is not None:
            self._view.append_item(item)

    def append_notice(self, item: TranscriptItem) -> None:
        """Mount a transient UI notice without persisting it to the session sidecar."""
        if self._view is not None:
            self._view.append_item(item)

    def switch_session(self, event: SessionSwitched) -> None:
        """Reset transcript state and replay the switched session into the log."""
        self._initial_items.clear()
        self._sink = TranscriptSink()
        self._prompt_preview = None
        self._queued_prompts = []
        self._steering_prompts = []
        if self._view is None:
            return
        self._view.clear()
        if self._banner is not None:
            self._view.append_item(self._banner)
        for item in event.replay_items:
            self._view.append_item(item)
        self._view.append_item(event.notice)

    def toggle_latest_fold(self) -> bool:
        """Toggle the most recent foldable block in the conversation log."""
        if self._view is None:
            return False
        return self._view.toggle_latest_fold()

    def advance_spinner(self) -> bool:
        """Advance the spinner frame when a turn is active; return True if it changed."""
        live = self._sink.live
        if not live.turn_active:
            return False
        live.spinner_frame += 1
        return True

    def set_pending_prompts(self, queued: list[str], steering: list[str]) -> None:
        """Store pending prompt snapshots for the live viewport."""
        self._queued_prompts = list(queued)
        self._steering_prompts = list(steering)

    def set_prompt_preview(self, lines: list[str] | None) -> None:
        """Override the Live preview while a modal prompt is active, or clear it."""
        if lines is None:
            self._prompt_preview = None
            self._sink.live.pending_preview = []
        else:
            self._prompt_preview = list(lines)

    def render_live(self, columns: int, now: float) -> Text:
        """Render the composed live viewport (turn state + modal/pending overlays)."""
        return render_live(self.live_snapshot(), columns, now)
