"""Textual REPL application orchestrating the worker thread, controllers, and widgets."""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import OptionList

from ..context import estimate_messages_tokens
from ..output import OutputChunk, Span, TranscriptItem
from ..runtime import PERMISSION_MODES, PromptFallback, PromptRequest, QueuedPrompt, RuntimeState
from ..session import Session, format_session_label, list_sessions
from ..slash import SlashContext, SlashRegistry, dispatch_slash
from ..wire import Line, PromptEcho, TurnEnded, TurnStarted, Wire, WireEvent
from .blocks import BlockLog
from .completion import CompletionController, CompletionSource
from .events import render_user_prompt
from .paste import PasteCache
from .prompts import ApprovalController
from .render import render_live
from .theme import AGENT_THEME
from .transcript import TranscriptSink
from .widgets import HintBar, LivePanel, PromptInput, QuestionLine, StatusBar


class AgentApp(App[None]):
    """Interactive Textual REPL frontend."""

    INLINE_PADDING = 0
    CSS_PATH = "styles/default.tcss"

    BINDINGS = [
        Binding("escape", "escape_key", "abort / close menu", show=False),
        Binding("ctrl+c", "abort_or_quit", "abort turn / quit", show=False),
        Binding(
            "ctrl+j",
            "steer_queued",
            "steer queued prompt",
            show=False,
            priority=True,
        ),
        Binding(
            "ctrl+o",
            "toggle_last_fold",
            "expand / collapse block",
            show=False,
            priority=True,
        ),
        Binding(
            "shift+tab",
            "cycle_mode",
            "cycle permission mode",
            show=False,
            priority=True,
        ),
    ]

    def __init__(
        self,
        state: RuntimeState,
        run_turn: Callable[[str, Wire], None],
        make_slash_context: Callable[[], SlashContext],
        initial_output: OutputChunk | str = "",
        initial_transcript: list[TranscriptItem] | None = None,
        on_transcript: Callable[[TranscriptItem], None] | None = None,
        drain_pending: Callable[[], list[str]] | None = None,
        slash_registry: SlashRegistry | None = None,
        cwd: Path | None = None,
        session: Session | None = None,
        on_session_changed: Callable[[Session], None] | None = None,
    ) -> None:
        super().__init__()
        self.register_theme(AGENT_THEME)
        self.theme = AGENT_THEME.name

        self._state = state
        self._run_turn = run_turn
        self._make_slash_context = make_slash_context
        self._on_transcript = on_transcript
        self._drain_pending = drain_pending
        self._slash_registry = slash_registry
        self._cwd = cwd
        self._session = session
        self._on_session_changed = on_session_changed

        self._paste_cache = PasteCache()
        self._job_queue: queue.Queue[QueuedPrompt | str] = queue.Queue()
        self._busy = threading.Event()
        self._event_queue: queue.Queue[list[WireEvent]] = queue.Queue()
        self._wake_lock = threading.Lock()
        self._wake_pending = False

        self._transcript = TranscriptSink()
        self._live = self._transcript.live
        self._completion_ctrl: CompletionController | None = None
        self._approval_ctrl: ApprovalController | None = None

        self._banner: OutputChunk | None = None
        self._initial_items: list[TranscriptItem] = list(initial_transcript or [])
        if initial_output:
            banner = (
                OutputChunk(initial_output) if isinstance(initial_output, str) else initial_output
            )
            self._banner = banner
            self._initial_items.insert(0, banner)

    @property
    def session(self) -> Session | None:
        """Return the currently active session, if any."""
        return self._session

    def compose(self) -> ComposeResult:
        """Compose the vertical stack of REPL widgets."""
        with Vertical():
            yield BlockLog(id="log")
            yield LivePanel(id="live")
            yield QuestionLine(id="question")
            yield OptionList(id="completion")
            yield PromptInput(id="prompt")
            yield HintBar(id="hints")
            yield StatusBar(self._state, self._cwd, id="status")

    def on_mount(self) -> None:
        """Initialize controllers, replay initial history after layout, and start the worker."""
        self.call_after_refresh(self._replay_initial_items)

        self._prompt = self.query_one(PromptInput)
        menu = self.query_one(OptionList)
        question_line = self.query_one(QuestionLine)

        self._completion_ctrl = CompletionController(
            CompletionSource(self._slash_registry, self._cwd),
            menu,
            self._prompt,
        )
        self._approval_ctrl = ApprovalController(
            self._state,
            self._live,
            question_line,
            menu,
            on_change=self._on_approval_changed,
        )

        self._prompt.completion_handler = self._completion_ctrl.handle_key
        self._prompt.prompt_key_handler = self._approval_ctrl.handle_key
        self._prompt.paste_cache = self._paste_cache
        self._prompt.set_permission_mode(self._state.permission_mode)
        self._prompt.focus()
        self.set_terminal_cursor(True)

        self._state.asker = self._ask_from_worker
        self._worker = threading.Thread(target=self._work_loop, daemon=True)
        self._worker.start()
        self.set_interval(0.12, self._tick_spinner)

    # ---- Worker thread & wire drain -----------------------------------------

    def _drain_pending_into_jobs(self) -> None:
        """Move any remaining steered or queued prompts from RuntimeState into ``_job_queue``."""
        for item in self._state.drain_steer():
            self._job_queue.put(item)
        for item in self._state.drain_input():
            self._job_queue.put(item)

    def _work_loop(self) -> None:
        """Background worker thread executing agent turns and draining due cron jobs."""
        while True:
            if self._drain_pending is None:
                job = self._job_queue.get()
            else:
                try:
                    job = self._job_queue.get(timeout=1.0)
                except queue.Empty:
                    job = None

            if job == "__EXIT__":
                self._busy.clear()
                break

            if job is not None:
                self._state.abort_event.clear()
                self._busy.set()
                try:
                    wire = Wire()
                    wire.sink = self._worker_sink
                    if isinstance(job, QueuedPrompt):
                        self._worker_sink([PromptEcho(job.display), TurnStarted()])
                        prompt_text = job.prompt
                    else:
                        self._worker_sink([TurnStarted()])
                        prompt_text = job
                    self._run_turn(prompt_text, wire)
                except Exception as exc:
                    detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
                    self._worker_sink([Line(f"[error] {exc}\n{detail}")])
                finally:
                    self._worker_sink([TurnEnded()])
                    self._drain_pending_into_jobs()
                    if self._job_queue.empty():
                        self._busy.clear()

            self._drain_pending_into_jobs()

            if self._drain_pending is not None:
                for prompt in self._drain_pending():
                    self._enqueue_cron_prompt(prompt)

    def _worker_sink(self, batch: list[WireEvent]) -> None:
        """Enqueue a wire event batch and schedule at most one coalesced UI drain."""
        self._event_queue.put(batch)
        with self._wake_lock:
            if self._wake_pending:
                return
            self._wake_pending = True
        try:
            self.call_from_thread(self._drain_events)
        except RuntimeError:
            pass

    def _enqueue_cron_prompt(self, text: str) -> None:
        """Dispatch a due cron prompt or slash command from the worker thread."""
        text = text.strip()
        if not text or text == "/exit":
            return
        if text.startswith("/"):
            result = dispatch_slash(text, self._current_slash_context())
            if result.handled and result.message:
                self._worker_sink([Line(str(result.message))])
            if result.should_query:
                self._worker_sink([PromptEcho(result.prompt)])
                self._job_queue.put(result.prompt)
            return
        self._worker_sink([PromptEcho(text)])
        self._job_queue.put(text)

    def _drain_events(self) -> None:
        """Consume all queued wire event batches on the UI thread and update widgets."""
        with self._wake_lock:
            self._wake_pending = False
        batches: list[list[WireEvent]] = []
        while True:
            try:
                batches.append(self._event_queue.get_nowait())
            except queue.Empty:
                break
        if not batches:
            return
        for batch in batches:
            for item in self._transcript.handle_batch(batch):
                self._commit_item(item)
        self.query_one(BlockLog).update_streaming_text(self._live.streaming_text())
        self._refresh_live()
        self._sync_status()

    def _tick_spinner(self) -> None:
        """Advance the LiveArea spinner frame while a turn is active."""
        if self._live.turn_active:
            self._live.spinner_frame += 1
            self._refresh_live()

    # ---- Log committing & UI refresh ----------------------------------------

    def _commit_item(self, item: TranscriptItem) -> None:
        """Persist ``item`` to the transcript sidecar and mount it into BlockLog."""
        if self._on_transcript is not None:
            self._on_transcript(item)
        self.query_one(BlockLog).append_item(item)

    def _replay_initial_items(self) -> None:
        """Mount the startup banner and resumed transcript items without re-persisting them."""
        if not self._initial_items:
            return
        log = self.query_one(BlockLog)
        for item in self._initial_items:
            log.append_item(item)
        self._initial_items.clear()

    def _refresh_live(self) -> None:
        """Re-render the LivePanel widget."""
        queued, steering = self._state.pending_prompts_snapshot()
        self._live.queued_prompts = queued
        self._live.steering_prompts = steering
        live_panel = self.query_one(LivePanel)
        width = live_panel.content_size.width or max(self.size.width - 4, 1)
        live_panel.update(render_live(self._live, max(width, 1), time.monotonic()))

    def _sync_status(self) -> None:
        """Sync the PromptInput border class and StatusBar with ``RuntimeState``."""
        self.query_one(PromptInput).set_permission_mode(self._state.permission_mode)
        self.query_one(StatusBar).refresh_status()

    # ---- Interactive approval & choice prompts ------------------------------

    def _ask_from_worker(self, request: PromptRequest | PromptFallback) -> Any:
        """Block the worker thread until the user answers ``request`` or the turn is aborted."""
        assert isinstance(request, dict)
        default_cancel: Any = "0" if request.get("type") == "choice" else False
        if self._state.abort_event.is_set():
            return default_cancel
        result_queue: queue.Queue[Any] = queue.Queue()
        try:
            self.call_from_thread(self._begin_prompt, request, result_queue)
        except RuntimeError:
            return default_cancel
        while True:
            try:
                return result_queue.get(timeout=0.05)
            except queue.Empty:
                if self._state.abort_event.is_set():
                    try:
                        self.call_from_thread(self._cancel_prompt_for_queue, result_queue)
                    except RuntimeError:
                        pass
                    try:
                        return result_queue.get(timeout=0.1)
                    except queue.Empty:
                        return default_cancel

    def _begin_prompt(self, request: PromptRequest, result_queue: queue.Queue[Any]) -> None:
        """Start an interactive approval or choice prompt via ApprovalController."""
        if self._state.abort_event.is_set():
            result_queue.put("0" if request.get("type") == "choice" else False)
            return
        if self._approval_ctrl is not None:
            self._approval_ctrl.begin(request, result_queue)

    def _cancel_prompt_for_queue(self, result_queue: queue.Queue[Any]) -> None:
        """Dismiss the active approval or choice prompt if it is waiting on ``result_queue``."""
        if (
            self._approval_ctrl is not None
            and self._approval_ctrl.pending is not None
            and self._approval_ctrl.pending.result_queue is result_queue
        ):
            self._approval_ctrl.handle_key("escape")

    def _on_approval_changed(self, answer_chunk: OutputChunk | None) -> None:
        """Refresh UI panels when an approval prompt opens or resolves."""
        self._refresh_live()
        self._sync_status()
        if answer_chunk is not None:
            self._commit_item(answer_chunk)

    # ---- User input & slash routing -----------------------------------------

    def _submit_text(self, text: str) -> None:
        """Handle user prompt submission: dispatch slash commands or enqueue a model turn."""
        text = text.strip()
        if not text:
            return
        if text.startswith("/"):
            self._route_slash_command(text)
            return

        expanded = self._paste_cache.expand(text)
        if self._busy.is_set():
            self._state.enqueue_input(expanded, display=text)
            self._refresh_live()
        else:
            self._commit_item(render_user_prompt(text))
            self._job_queue.put(expanded)

    def _current_slash_context(self) -> SlashContext:
        """Build the current SlashContext, keeping ``session_id`` synced with hot-reloads."""
        ctx = self._make_slash_context()
        if self._session is not None:
            ctx.session_id = self._session.session_id
        return ctx

    def _route_slash_command(self, text: str) -> bool:
        """Execute a slash command locally and commit its output."""
        cmd_tokens = text[1:].strip().split()
        cmd_name = cmd_tokens[0] if cmd_tokens else ""
        if self._busy.is_set() and cmd_name in ("resume", "undo"):
            self._commit_item(OutputChunk(f"Cannot /{cmd_name} while a turn is running.\n"))
            return True

        result = dispatch_slash(text, self._current_slash_context())
        if not result.handled:
            return False
        if result.choose_session:
            self._open_resume_picker()
            return True
        if result.resume_session_id:
            self._switch_session(result.resume_session_id, notice=str(result.message))
            return True
        self._sync_status()
        if result.message:
            if result.spans:
                self._commit_item(
                    OutputChunk(
                        str(result.message) + "\n",
                        spans=(*result.spans, Span("\n")),
                    )
                )
            else:
                self._commit_item(OutputChunk(str(result.message) + "\n"))
        if result.should_query:
            if self._busy.is_set():
                self._state.enqueue_input(result.prompt, display=result.prompt)
                self._refresh_live()
            else:
                self._commit_item(render_user_prompt(result.prompt))
                self._job_queue.put(result.prompt)
        if result.should_exit:
            self.exit()
        return True

    def _open_resume_picker(self) -> None:
        """Open an interactive OptionList menu to choose and hot-reload a saved session."""
        if self._busy.is_set():
            self._commit_item(OutputChunk("Cannot /resume while a turn is running.\n"))
            return
        ctx = self._current_slash_context()
        cwd = self._cwd or ctx.cwd
        current_id = ctx.session_id
        summaries = list_sessions(cwd)
        if not summaries:
            notice = "No sessions found."
            self._commit_item(
                OutputChunk(notice + "\n", spans=(Span(notice, "help.description"), Span("\n")))
            )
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
        if self._approval_ctrl is None:
            return

        def _on_pick(option_index: int) -> None:
            if 0 <= option_index < len(candidates):
                self._switch_session(candidates[option_index].session_id)
            else:
                notice = "Resume cancelled."
                self.query_one(BlockLog).append_item(
                    OutputChunk(
                        notice + "\n",
                        spans=(Span(notice, "help.description"), Span("\n")),
                    )
                )

        self._approval_ctrl.begin(
            {
                "type": "choice",
                "question": "Select a session to resume:",
                "labels": labels,
                "default": default_idx,
                "cancel_label": "Cancel",
            },
            on_resolve=_on_pick,
        )

    def _switch_session(self, session_id: str, *, notice: str = "") -> bool:
        """Load ``session_id``, update runtime state, and hot-reload the conversation log."""
        if self._busy.is_set():
            self._commit_item(OutputChunk("Cannot /resume while a turn is running.\n"))
            return False

        cwd = self._cwd or self._make_slash_context().cwd
        session = Session.resolve(cwd, session_id)
        if session is None:
            self._commit_item(OutputChunk(f"Session not found: {session_id}\n"))
            return False

        saved = session.preferences
        if saved is not None:
            mode = saved.get("permission_mode")
            if mode in PERMISSION_MODES:
                self._state.permission_mode = mode
            model = saved.get("model")
            if model:
                self._state.model = model

        self._state.on_preferences_changed = lambda: session.save_preferences(
            permission_mode=self._state.permission_mode,
            model=self._state.model,
        )
        session.save_preferences(
            permission_mode=self._state.permission_mode,
            model=self._state.model,
        )

        if self._state.context_budget is not None:
            self._state.context_budget.reset_all(estimate_messages_tokens(session.history))

        self._state.clear_todos()
        self._session = session
        self._on_transcript = session.append_transcript
        if self._on_session_changed is not None:
            self._on_session_changed(session)

        self._initial_items.clear()
        self._transcript = TranscriptSink()
        self._live = self._transcript.live
        if self._approval_ctrl is not None:
            self._approval_ctrl._live = self._live

        log = self.query_one(BlockLog)
        log.clear_blocks()
        if self._banner is not None:
            log.append_item(self._banner)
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
        self._refresh_live()
        self._sync_status()
        return True

    def on_text_area_changed(self, _message: PromptInput.Changed) -> None:
        """Refresh autocomplete suggestions whenever the prompt text changes."""
        if self._approval_ctrl is not None and self._approval_ctrl.is_active:
            return
        if self._completion_ctrl is not None:
            self._completion_ctrl.refresh()

    def on_prompt_input_submitted(self, message: PromptInput.Submitted) -> None:
        """Record prompt history, submit the text, and clear the input editor."""
        is_prompt_active = self._approval_ctrl is not None and self._approval_ctrl.is_active
        if not is_prompt_active and message.text.strip():
            self._prompt.record_history(message.text)
        self._submit_text(message.text)
        self._prompt.load_text("")

    def on_prompt_input_abort(self, _message: PromptInput.Abort) -> None:
        """Handle Ctrl+C pressed inside PromptInput."""
        self.action_abort_or_quit()

    # ---- Terminal cursor & clipboard ----------------------------------------

    def set_terminal_cursor(self, visible: bool) -> None:
        """Show or hide the terminal hardware cursor so macOS IME windows anchor to the caret."""
        driver = self._driver
        if driver is None or self.is_headless:
            return
        driver.write("\x1b[?25h" if visible else "\x1b[?25l")
        driver.flush()

    def copy_to_clipboard(self, text: str) -> None:
        """Copy ``text`` via OSC 52 and pipe to ``pbcopy`` on macOS."""
        super().copy_to_clipboard(text)
        if sys.platform == "darwin" and not self.is_headless:
            threading.Thread(target=_pbcopy, args=(text,), daemon=True).start()

    def on_text_selected(self) -> None:
        """Notify the user that Ctrl+C copies the active mouse selection."""
        if self.is_headless or not self.screen.get_selected_text():
            return
        self.notify("Text selected \u2014 ctrl+c copies it", timeout=2)

    def _copy_selection(self) -> bool:
        """Copy and clear any active screen text selection; return True if copied."""
        selection = self.screen.get_selected_text()
        if not selection:
            return False
        self.copy_to_clipboard(selection)
        self.screen.clear_selection()
        return True

    # ---- Key actions --------------------------------------------------------

    def action_escape_key(self) -> None:
        """Dismiss the active modal/completion menu or abort the running turn."""
        if self._approval_ctrl is not None and self._approval_ctrl.is_active:
            self._approval_ctrl.handle_key("escape")
            return
        if self._completion_ctrl is not None and self._completion_ctrl.is_open:
            self._completion_ctrl.hide()
            return
        self._state.abort_event.set()

    def action_abort_or_quit(self) -> None:
        """Copy selected text, abort an active turn, or exit the REPL when idle."""
        if self._copy_selection():
            return
        if self._approval_ctrl is not None and self._approval_ctrl.is_active:
            if self._busy.is_set():
                self._state.abort_event.set()
            self._approval_ctrl.handle_key("escape")
            return
        if self._busy.is_set():
            self._state.abort_event.set()
        else:
            self.exit()

    def action_steer_queued(self) -> None:
        """Promote any queued user prompts into the mid-turn steer queue."""
        if not self._busy.is_set():
            return
        if self._state.promote_to_steer() > 0:
            self._refresh_live()

    def action_cycle_mode(self) -> None:
        """Cycle to the next permission mode and refresh the status bar."""
        self._state.cycle_permission_mode()
        self._sync_status()

    def action_toggle_last_fold(self) -> None:
        """Expand or collapse the most recent foldable block in BlockLog."""
        self.query_one(BlockLog).toggle_latest_fold()


def _pbcopy(text: str) -> None:
    """Write ``text`` to the macOS clipboard via ``pbcopy``."""
    try:
        subprocess.run(
            ["pbcopy"],
            input=text.encode("utf-8"),
            timeout=2,
            check=False,
            capture_output=True,
        )
    except OSError, subprocess.SubprocessError:
        pass


def run_interactive_shell(
    state: RuntimeState,
    run_turn: Callable[[str, Wire], None],
    make_slash_context: Callable[[], SlashContext],
    initial_output: OutputChunk | str = "",
    initial_transcript: list[TranscriptItem] | None = None,
    on_transcript: Callable[[TranscriptItem], None] | None = None,
    drain_pending: Callable[[], list[str]] | None = None,
    slash_registry: SlashRegistry | None = None,
    cwd: Path | None = None,
    session: Session | None = None,
    on_session_changed: Callable[[Session], None] | None = None,
) -> None:
    """Launch the interactive Textual REPL and clean up the worker thread on exit."""
    os.environ.setdefault("TEXTUAL_DISABLE_KITTY_KEY", "1")
    app = AgentApp(
        state,
        run_turn,
        make_slash_context,
        initial_output,
        initial_transcript,
        on_transcript,
        drain_pending,
        slash_registry,
        cwd,
        session=session,
        on_session_changed=on_session_changed,
    )
    try:
        app.run(inline=False, inline_no_clear=True)
    finally:
        state.abort_event.set()
        state.asker = None
        app._job_queue.put("__EXIT__")
        if hasattr(app, "_worker") and app._worker.is_alive():
            app._worker.join(timeout=1.0)
