"""Headless session controller emitting one-way events to drive UI frontends."""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_code.llm import estimate_messages_tokens
from agent_code.presentation import (
    Line,
    LineKind,
    OutputChunk,
    PromptEcho,
    Span,
    TranscriptItem,
    TurnEnded,
    TurnStarted,
    Wire,
    WireEvent,
)

from .session_manager import Session
from .slash import SlashContext, SlashRegistry, dispatch_slash
from .state import PERMISSION_MODES, QueuedPrompt, RuntimeState


@dataclass(frozen=True)
class WireBatch:
    """Batch of wire events emitted by the active turn or prompt queue."""

    events: list[WireEvent]


@dataclass(frozen=True)
class SessionSwitched:
    """Notification that the active session was hot-reloaded."""

    session: Session
    replay_items: list[TranscriptItem]
    notice: OutputChunk


@dataclass(frozen=True)
class SessionPickRequested:
    """Request for the frontend to open an interactive session picker."""

    cwd: Path
    current_id: str | None


@dataclass(frozen=True)
class SessionStateChanged:
    """Notification that runtime state (mode, model, provider, or queues) changed."""

    permission_mode: str = ""
    model: str = ""
    provider: str = ""
    queued_prompts: tuple[str, ...] = ()
    steering_prompts: tuple[str, ...] = ()


@dataclass(frozen=True)
class SessionExitRequested:
    """Notification that the user requested to exit the session."""


SessionEvent = (
    WireBatch
    | SessionSwitched
    | SessionPickRequested
    | SessionStateChanged
    | SessionExitRequested
)

SessionListener = Callable[[SessionEvent], None]


class AgentSession:
    """UI-agnostic session orchestrator driving frontends through a one-way event stream.

    Owns the turn job queue, slash command routing, cron prompt polling, and session
    hot-reloading without holding any UI rendering instances (such as ``TranscriptSink``).
    """

    def __init__(
        self,
        state: RuntimeState,
        run_turn: Callable[[str, Wire], Awaitable[None]],
        make_slash_context: Callable[[], SlashContext] | None = None,
        initial_transcript: list[TranscriptItem] | None = None,
        on_transcript: Callable[[TranscriptItem], None] | None = None,
        poll_due: Callable[[], list[str]] | None = None,
        slash_registry: SlashRegistry | None = None,
        cwd: Path | None = None,
        session: Session | None = None,
        on_session_changed: Callable[[Session], None] | None = None,
        context_window: int = 0,
    ) -> None:
        self.state = state
        self.run_turn = run_turn
        self._make_slash_context = make_slash_context
        self._on_transcript = (
            on_transcript
            if on_transcript is not None
            else (session.append_transcript if session is not None else None)
        )
        self._poll_due = poll_due
        self.slash_registry = slash_registry
        self.cwd = cwd
        self._session = session
        self._on_session_changed = on_session_changed
        self._context_window = context_window

        self._job_queue: asyncio.Queue[QueuedPrompt | str] = asyncio.Queue()
        self.busy = False
        self._turn_task: asyncio.Task[None] | None = None
        self._wire_pending = False

        self._initial_transcript: list[TranscriptItem] = list(initial_transcript or [])
        self._listeners: list[SessionListener] = []
        self.schedule_wire_drain: Callable[[Callable[[], None]], Any] | None = None

    @property
    def session(self) -> Session | None:
        """Return the currently active session, if any."""
        return self._session

    @property
    def has_cron(self) -> bool:
        """Return True when a cron polling callback is configured."""
        return self._poll_due is not None

    def subscribe(self, listener: SessionListener) -> Callable[[], None]:
        """Register a one-way event listener and return an unsubscribe callback."""
        self._listeners.append(listener)

        def _unsubscribe() -> None:
            if listener in self._listeners:
                self._listeners.remove(listener)

        return _unsubscribe

    def _emit(self, event: SessionEvent) -> None:
        """Broadcast ``event`` to all subscribed frontend listeners."""
        for listener in list(self._listeners):
            listener(event)

    def emit_wire(self, events: list[WireEvent]) -> None:
        """Emit a batch of wire events to all subscribers."""
        if events:
            self._emit(WireBatch(events))

    def emit_line(
        self,
        text: str,
        *,
        kind: LineKind = "notice",
        spans: tuple[Span, ...] = (),
    ) -> None:
        """Emit a session-scoped notification line over the wire channel."""
        self.emit_wire([Line(text, kind=kind, spans=spans)])

    def _emit_state_changed(self) -> None:
        """Broadcast a self-contained snapshot of the changed runtime state."""
        queued, steering = self.state.pending_prompts_snapshot()
        self._emit(
            SessionStateChanged(
                permission_mode=self.state.permission_mode,
                model=self.state.model,
                provider=self.state.provider,
                queued_prompts=tuple(queued),
                steering_prompts=tuple(steering),
            )
        )

    def record_transcript(self, item: TranscriptItem) -> None:
        """Persist a committed transcript item to the active session's sidecar."""
        if self._on_transcript is not None:
            self._on_transcript(item)

    def take_initial_transcript(self) -> list[TranscriptItem]:
        """Drain and return initial resumed transcript items without re-persisting them."""
        if not self._initial_transcript:
            return []
        items = list(self._initial_transcript)
        self._initial_transcript.clear()
        return items

    # ---- Turn loop & wire drain ---------------------------------------------

    def start(self) -> asyncio.Task[None]:
        """Start the sequential turn job loop on the running asyncio event loop."""
        if self._turn_task is None or self._turn_task.done():
            self._turn_task = asyncio.create_task(self._job_loop())
        return self._turn_task

    def stop(self) -> None:
        """Signal abort and cancel the running turn job loop task."""
        self.state.abort_event.set()
        if self._turn_task is not None and not self._turn_task.done():
            self._turn_task.cancel()

    def _drain_steer_into_jobs(self) -> None:
        """Move any remaining steered or queued prompts from RuntimeState into ``_job_queue``."""
        for item in self.state.drain_steer():
            self._job_queue.put_nowait(item)
        for item in self.state.drain_input():
            self._job_queue.put_nowait(item)

    async def _job_loop(self) -> None:
        """Run agent turns sequentially, draining queued and cron prompts."""
        while True:
            self._drain_steer_into_jobs()
            try:
                job = await self._job_queue.get()
            except asyncio.CancelledError:
                return
            await self._run_job(job)

    async def _run_job(self, job: QueuedPrompt | str) -> None:
        """Execute one queued prompt as a turn and settle the busy state afterward."""
        self.state.abort_event.clear()
        self.busy = True
        wire = Wire()
        wire.notify = lambda: self._request_wire_drain(wire)
        try:
            if isinstance(job, QueuedPrompt):
                self.emit_wire([PromptEcho(job.display), TurnStarted()])
                prompt_text = job.prompt
            else:
                self.emit_wire([TurnStarted()])
                prompt_text = job
            await self.run_turn(prompt_text, wire)
        except Exception as exc:
            detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.emit_wire([Line(f"[error] {exc}\n{detail}", kind="error")])
        finally:
            self.flush_wire(wire)
            self.emit_wire([TurnEnded()])
            self.busy = False

    def _request_wire_drain(self, wire: Wire) -> None:
        """Request at most one deferred wire drain per frame (or flush immediately if headless)."""
        if self._wire_pending:
            return
        self._wire_pending = True
        if self.schedule_wire_drain is not None:
            self.schedule_wire_drain(lambda: self.flush_wire(wire))
        else:
            self.flush_wire(wire)

    def flush_wire(self, wire: Wire) -> None:
        """Drain all pending wire events and broadcast them as a ``WireBatch``."""
        self._wire_pending = False
        batch = wire.drain()
        if batch:
            self.emit_wire(batch)

    # ---- Cron polling -------------------------------------------------------

    def poll_cron(self) -> None:
        """Dispatch any due cron prompts enqueued since the last poll."""
        if self._poll_due is None:
            return
        for prompt in self._poll_due():
            self.enqueue_cron_prompt(prompt)

    def enqueue_cron_prompt(self, text: str) -> None:
        """Dispatch a due cron prompt or slash command."""
        text = text.strip()
        if not text or text == "/exit":
            return
        if text.startswith("/"):
            result = dispatch_slash(text, self.current_slash_context())
            if result.handled and result.message:
                self.emit_wire([Line(str(result.message))])
            if result.should_query:
                self.emit_wire([PromptEcho(result.prompt)])
                self._job_queue.put_nowait(result.prompt)
            return
        self.emit_wire([PromptEcho(text)])
        self._job_queue.put_nowait(text)

    # ---- User input, steering, and slash routing ----------------------------

    def submit_text(self, text: str, *, expanded: str | None = None) -> None:
        """Handle user prompt submission: dispatch slash commands or enqueue a model turn."""
        text = text.strip()
        if not text:
            return
        if text.startswith("/"):
            self.route_slash_command(text)
            return

        prompt_text = expanded if expanded is not None else text
        if self.busy:
            self.state.enqueue_input(prompt_text, display=text)
            self._emit_state_changed()
        else:
            self.emit_wire([PromptEcho(text)])
            self._job_queue.put_nowait(prompt_text)

    def abort(self) -> None:
        """Signal the active turn to abort."""
        self.state.abort_event.set()

    def steer_queued(self) -> bool:
        """Promote any queued user prompts into the mid-turn steer queue."""
        if not self.busy:
            return False
        if self.state.promote_to_steer() > 0:
            self._emit_state_changed()
            return True
        return False

    def cycle_permission_mode(self) -> str:
        """Cycle to the next permission mode and emit a state change event."""
        mode = self.state.cycle_permission_mode()
        self._emit_state_changed()
        return mode

    def current_slash_context(self) -> SlashContext:
        """Build the current SlashContext, keeping ``session_id`` synced with hot-reloads."""
        if self._make_slash_context is not None:
            ctx = self._make_slash_context()
            if self._session is not None:
                ctx.session_id = self._session.session_id
            return ctx
        return SlashContext(
            cwd=self.cwd or Path.cwd(),
            permission_mode=self.state.permission_mode,
            model=self.state.model,
            provider=self.state.provider,
            session_id=self._session.session_id if self._session is not None else None,
            state=self.state,
            registry=self.slash_registry,
            context_window=self._context_window,
        )

    def route_slash_command(self, text: str) -> bool:
        """Execute a slash command locally and emit resulting events."""
        cmd_tokens = text[1:].strip().split()
        cmd_name = cmd_tokens[0] if cmd_tokens else ""
        if self.busy and cmd_name in ("resume", "undo"):
            self.emit_line(f"Cannot /{cmd_name} while a turn is running.", kind="warning")
            return True

        ctx = self.current_slash_context()
        result = dispatch_slash(text, ctx)
        if not result.handled:
            return False
        if result.choose_session:
            self._emit(SessionPickRequested(cwd=self.cwd or ctx.cwd, current_id=ctx.session_id))
            return True
        if result.resume_session_id:
            self.switch_session(result.resume_session_id, notice=str(result.message))
            return True
        self._emit_state_changed()
        if result.message:
            if result.spans:
                self.emit_line(
                    str(result.message),
                    spans=(*result.spans, Span("\n")),
                )
            else:
                self.emit_line(str(result.message))
        if result.should_query:
            if self.busy:
                self.state.enqueue_input(result.prompt, display=result.prompt)
                self._emit_state_changed()
            else:
                self.emit_wire([PromptEcho(result.prompt)])
                self._job_queue.put_nowait(result.prompt)
        if result.should_exit:
            self._emit(SessionExitRequested())
        return True

    def switch_session(self, session_id: str, *, notice: str = "") -> bool:
        """Load ``session_id``, update runtime state, and emit ``SessionSwitched``."""
        if self.busy:
            self.emit_line("Cannot /resume while a turn is running.", kind="warning")
            return False

        cwd = self.cwd or self.current_slash_context().cwd
        resolved = Session.resolve(cwd, session_id)
        if resolved is None:
            self.emit_line(f"Session not found: {session_id}", kind="warning")
            return False

        saved = resolved.preferences
        if saved is not None:
            mode = saved.get("permission_mode")
            if mode in PERMISSION_MODES:
                self.state.permission_mode = mode
            model = saved.get("model")
            if model:
                self.state.model = model

        self.state.on_preferences_changed = lambda: resolved.save_preferences(
            permission_mode=self.state.permission_mode,
            model=self.state.model,
        )
        resolved.save_preferences(
            permission_mode=self.state.permission_mode,
            model=self.state.model,
        )

        if self.state.context_budget is not None:
            self.state.context_budget.reset_all(estimate_messages_tokens(resolved.history))

        self.state.clear_todos()
        if self._on_session_changed is not None:
            self._on_session_changed(resolved)

        self._session = resolved
        self._on_transcript = resolved.append_transcript
        self._initial_transcript.clear()

        if notice:
            notice_chunk = OutputChunk(notice + "\n")
        else:
            message = f"Resumed session {resolved.session_id}"
            notice_chunk = OutputChunk(
                message + "\n",
                spans=(Span(message, "help.description"), Span("\n")),
            )

        self._emit(
            SessionSwitched(
                session=resolved,
                replay_items=resolved.replay_items(),
                notice=notice_chunk,
            )
        )
        return True
