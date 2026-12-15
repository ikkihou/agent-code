"""Headless session controller bridging UI frontends and the agent loop."""

from __future__ import annotations

import asyncio
import traceback
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from .context import estimate_messages_tokens
from .output import OutputChunk, Span, TranscriptItem
from .runtime import PERMISSION_MODES, QueuedPrompt, RuntimeState
from .session import Session
from .slash import SlashContext, SlashRegistry, dispatch_slash
from .ui.transcript.events import render_user_prompt
from .ui.transcript.live import LiveArea
from .ui.transcript.sink import TranscriptSink
from .wire import Line, PromptEcho, TurnEnded, TurnStarted, Wire, WireEvent


class AgentSession:
    """UI-agnostic session orchestrator owning the turn queue, slash routing, and transcript state."""

    def __init__(
        self,
        state: RuntimeState,
        run_turn: Callable[[str, Wire], Awaitable[None]],
        make_slash_context: Callable[[], SlashContext] | None = None,
        initial_output: OutputChunk | str = "",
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

        self.transcript = TranscriptSink()

        self.banner: OutputChunk | None = None
        self._initial_items: list[TranscriptItem] = list(initial_transcript or [])
        if initial_output:
            banner = (
                OutputChunk(initial_output) if isinstance(initial_output, str) else initial_output
            )
            self.banner = banner
            self._initial_items.insert(0, banner)

        # UI listener callbacks attached by the frontend
        self.on_commit: Callable[[TranscriptItem], None] | None = None
        self.on_streaming_text: Callable[[str], None] | None = None
        self.on_ui_refresh: Callable[[], None] | None = None
        self.on_session_reloaded: Callable[[list[TranscriptItem]], None] | None = None
        self.on_open_resume_picker: Callable[[], None] | None = None
        self.on_exit: Callable[[], None] | None = None
        self.schedule_wire_drain: Callable[[Callable[[], None]], Any] | None = None

    @property
    def session(self) -> Session | None:
        """Return the currently active session, if any."""
        return self._session

    @property
    def live(self) -> LiveArea:
        """Return the active LiveArea from the current TranscriptSink."""
        return self.transcript.live

    @property
    def has_cron(self) -> bool:
        """Return True when a cron polling callback is configured."""
        return self._poll_due is not None

    def take_initial_items(self) -> list[TranscriptItem]:
        """Drain and return initial banner and replay items without persisting them."""
        if not self._initial_items:
            return []
        items = list(self._initial_items)
        self._initial_items.clear()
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
                self.handle_batch([PromptEcho(job.display), TurnStarted()])
                prompt_text = job.prompt
            else:
                self.handle_batch([TurnStarted()])
                prompt_text = job
            await self.run_turn(prompt_text, wire)
        except asyncio.CancelledError:
            self.handle_batch([TurnEnded()])
            raise
        except Exception as exc:
            detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self.handle_batch([Line(f"[error] {exc}\n{detail}")])
        finally:
            self.flush_wire(wire)
            self.handle_batch([TurnEnded()])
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
        """Drain all pending wire events and apply them through ``handle_batch``."""
        self._wire_pending = False
        batch = wire.drain()
        if batch:
            self.handle_batch(batch)

    def handle_batch(self, batch: list[WireEvent]) -> list[TranscriptItem]:
        """Fold a wire event batch through TranscriptSink, persist items, and notify the UI."""
        items = self.transcript.handle_batch(batch)
        for item in items:
            self.commit_item(item)
        if self.on_streaming_text is not None:
            self.on_streaming_text(self.live.streaming_text())
        self._notify_ui()
        return items

    def commit_item(self, item: TranscriptItem) -> None:
        """Persist ``item`` to the transcript sidecar and notify the attached UI."""
        if self._on_transcript is not None:
            self._on_transcript(item)
        if self.on_commit is not None:
            self.on_commit(item)

    def _notify_ui(self) -> None:
        """Trigger a live panel and status bar refresh on the attached UI."""
        if self.on_ui_refresh is not None:
            self.on_ui_refresh()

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
                self.handle_batch([Line(str(result.message))])
            if result.should_query:
                self.handle_batch([PromptEcho(result.prompt)])
                self._job_queue.put_nowait(result.prompt)
            return
        self.handle_batch([PromptEcho(text)])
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
            self._notify_ui()
        else:
            self.commit_item(render_user_prompt(text))
            self._job_queue.put_nowait(prompt_text)

    def abort(self) -> None:
        """Signal the active turn to abort."""
        self.state.abort_event.set()

    def steer_queued(self) -> bool:
        """Promote any queued user prompts into the mid-turn steer queue."""
        if not self.busy:
            return False
        if self.state.promote_to_steer() > 0:
            self._notify_ui()
            return True
        return False

    def cycle_permission_mode(self) -> str:
        """Cycle to the next permission mode and notify the UI."""
        mode = self.state.cycle_permission_mode()
        self._notify_ui()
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
        """Execute a slash command locally and commit its output."""
        cmd_tokens = text[1:].strip().split()
        cmd_name = cmd_tokens[0] if cmd_tokens else ""
        if self.busy and cmd_name in ("resume", "undo"):
            self.commit_item(OutputChunk(f"Cannot /{cmd_name} while a turn is running.\n"))
            return True

        result = dispatch_slash(text, self.current_slash_context())
        if not result.handled:
            return False
        if result.choose_session:
            if self.on_open_resume_picker is not None:
                self.on_open_resume_picker()
            return True
        if result.resume_session_id:
            self.switch_session(result.resume_session_id, notice=str(result.message))
            return True
        self._notify_ui()
        if result.message:
            if result.spans:
                self.commit_item(
                    OutputChunk(
                        str(result.message) + "\n",
                        spans=(*result.spans, Span("\n")),
                    )
                )
            else:
                self.commit_item(OutputChunk(str(result.message) + "\n"))
        if result.should_query:
            if self.busy:
                self.state.enqueue_input(result.prompt, display=result.prompt)
                self._notify_ui()
            else:
                self.commit_item(render_user_prompt(result.prompt))
                self._job_queue.put_nowait(result.prompt)
        if result.should_exit and self.on_exit is not None:
            self.on_exit()
        return True

    def switch_session(self, session_id: str, *, notice: str = "") -> bool:
        """Load ``session_id``, update runtime state, and emit replay items for hot-reload."""
        if self.busy:
            self.commit_item(OutputChunk("Cannot /resume while a turn is running.\n"))
            return False

        cwd = self.cwd or self.current_slash_context().cwd
        resolved = Session.resolve(cwd, session_id)
        if resolved is None:
            self.commit_item(OutputChunk(f"Session not found: {session_id}\n"))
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
        self._initial_items.clear()
        self.transcript = TranscriptSink()

        replay: list[TranscriptItem] = []
        if self.banner is not None:
            replay.append(self.banner)
        replay.extend(resolved.replay_items())
        if notice:
            replay.append(OutputChunk(notice + "\n"))
        else:
            message = f"Resumed session {resolved.session_id}"
            replay.append(
                OutputChunk(
                    message + "\n",
                    spans=(Span(message, "help.description"), Span("\n")),
                )
            )

        if self.on_session_reloaded is not None:
            self.on_session_reloaded(replay)
        self._notify_ui()
        return True
