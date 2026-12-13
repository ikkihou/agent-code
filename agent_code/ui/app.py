"""Textual REPL application orchestrating the turn loop, controllers, and widgets."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
import traceback
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.widgets import OptionList

from ..llm import _ABORT_POLL_S
from ..output import OutputChunk, Span, TranscriptItem
from ..runtime import PromptRequest, QueuedPrompt, RuntimeState
from ..session import Session
from ..slash import SlashContext, SlashRegistry, dispatch_slash
from ..wire import Line, PromptEcho, TurnEnded, TurnStarted, Wire, WireEvent
from .chrome.panels import LivePanel, QuestionLine, StatusBar
from .input.completer import CompletionSource
from .input.completion_menu import CompletionController
from .input.paste import PasteCache
from .input.prompt import PromptInput
from .modals.approval import ApprovalController
from .modals.session_picker import open_resume_picker, switch_session
from .theme import AGENT_THEME
from .transcript.block_log import BlockLog
from .transcript.events import render_user_prompt
from .transcript.live import render_live
from .transcript.sink import TranscriptSink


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
        run_turn: Callable[[str, Wire], Awaitable[None]],
        make_slash_context: Callable[[], SlashContext],
        initial_output: OutputChunk | str = "",
        initial_transcript: list[TranscriptItem] | None = None,
        on_transcript: Callable[[TranscriptItem], None] | None = None,
        poll_due: Callable[[], list[str]] | None = None,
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
        self._poll_due = poll_due
        self._slash_registry = slash_registry
        self._cwd = cwd
        self._session = session
        self._on_session_changed = on_session_changed

        self._paste_cache = PasteCache()
        self._job_queue: asyncio.Queue[QueuedPrompt | str] = asyncio.Queue()
        self._busy = False
        self._turn_task: asyncio.Task[None] | None = None

        self._transcript = TranscriptSink()
        self._live = self._transcript.live
        self._completion_ctrl: CompletionController | None = None
        self._approval_ctrl: ApprovalController | None = None
        self._clipboard_tasks: set[asyncio.Task[None]] = set()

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
            yield StatusBar(self._state, self._cwd, id="status")

    def on_mount(self) -> None:
        """Initialize controllers, replay initial history after layout, and start the turn loop."""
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

        self._state.asker = self._ask
        self._turn_task = asyncio.create_task(self._job_loop())
        self._wire_pending = False
        self.set_interval(0.12, self._tick_spinner)
        if self._poll_due is not None:
            self.set_interval(1.0, self._poll_cron)

    # ---- Turn loop & wire drain ---------------------------------------------

    def _drain_steer_into_jobs(self) -> None:
        """Move any remaining steered or queued prompts from RuntimeState into ``_job_queue``."""
        for item in self._state.drain_steer():
            self._job_queue.put_nowait(item)
        for item in self._state.drain_input():
            self._job_queue.put_nowait(item)

    async def _job_loop(self) -> None:
        """Run agent turns sequentially on the UI loop, draining queued and cron prompts."""
        while True:
            self._drain_steer_into_jobs()
            try:
                job = await self._job_queue.get()
            except asyncio.CancelledError:
                return
            await self._run_job(job)

    async def _run_job(self, job: QueuedPrompt | str) -> None:
        """Execute one queued prompt as a turn and settle the busy state afterward."""
        self._state.abort_event.clear()
        self._busy = True
        wire = Wire()
        # notify defers draining to the next frame so adjacent TextDeltas coalesce.
        wire.notify = lambda: self._schedule_wire_drain(wire)
        try:
            if isinstance(job, QueuedPrompt):
                self._handle_batch([PromptEcho(job.display), TurnStarted()])
                prompt_text = job.prompt
            else:
                self._handle_batch([TurnStarted()])
                prompt_text = job
            await self._run_turn(prompt_text, wire)
        except asyncio.CancelledError:
            self._handle_batch([TurnEnded()])
            raise
        except Exception as exc:
            detail = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            self._handle_batch([Line(f"[error] {exc}\n{detail}")])
        finally:
            self._flush_wire(wire)
            self._handle_batch([TurnEnded()])
            self._busy = False

    def _schedule_wire_drain(self, wire: Wire) -> None:
        """Request at most one deferred wire drain per frame."""
        if self._wire_pending:
            return
        self._wire_pending = True
        self.call_after_refresh(self._flush_wire, wire)

    def _flush_wire(self, wire: Wire) -> None:
        """Apply all pending wire events to the widgets (runs on the UI loop)."""
        self._wire_pending = False
        batch = wire.drain()
        if batch:
            self._handle_batch(batch)

    def _handle_batch(self, batch: list[WireEvent]) -> None:
        """Apply a wire event batch to the widgets (runs on the UI loop)."""
        if not self.is_running:
            return
        for item in self._transcript.handle_batch(batch):
            self._commit_item(item)
        self.query_one(BlockLog).update_streaming_text(self._live.streaming_text())
        self._refresh_live()
        self._sync_status()

    def _poll_cron(self) -> None:
        """Dispatch any due cron prompts enqueued since the last poll."""
        if self._poll_due is None:
            return
        for prompt in self._poll_due():
            self._enqueue_cron_prompt(prompt)

    def _enqueue_cron_prompt(self, text: str) -> None:
        """Dispatch a due cron prompt or slash command from the UI loop."""
        text = text.strip()
        if not text or text == "/exit":
            return
        if text.startswith("/"):
            result = dispatch_slash(text, self._current_slash_context())
            if result.handled and result.message:
                self._handle_batch([Line(str(result.message))])
            if result.should_query:
                self._handle_batch([PromptEcho(result.prompt)])
                self._job_queue.put_nowait(result.prompt)
            return
        self._handle_batch([PromptEcho(text)])
        self._job_queue.put_nowait(text)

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
        if not self.is_running:
            return
        queued, steering = self._state.pending_prompts_snapshot()
        self._live.queued_prompts = queued
        self._live.steering_prompts = steering
        try:
            live_panel = self.query_one(LivePanel)
        except Exception:
            return
        width = live_panel.content_size.width or max(self.size.width - 4, 1)
        live_panel.update(render_live(self._live, max(width, 1), time.monotonic()))

    def _sync_status(self) -> None:
        """Sync the PromptInput border class and StatusBar with ``RuntimeState``."""
        if not self.is_running:
            return
        try:
            self.query_one(PromptInput).set_permission_mode(self._state.permission_mode)
            self.query_one(StatusBar).refresh_status()
        except Exception:
            return

    # ---- Interactive approval & choice prompts ------------------------------

    async def _ask(self, request: PromptRequest) -> Any:
        """Await the user's answer to ``request``, racing the abort signal.

        The approval menu resolves a ``Future`` from the UI loop; an abort set elsewhere
        (a tool, a hook, an external signal) dismisses the modal and settles the default.
        """
        if self._state.abort_event.is_set():
            return self._default_answer(request)
        choice = request.get("type") == "choice"
        future: asyncio.Future[Any] = asyncio.get_running_loop().create_future()

        def _resolve(option_index: int) -> None:
            if future.done():
                return
            future.set_result(self._answer(request, option_index))
            self._commit_item(self._answer_chunk(request, option_index))

        if self._approval_ctrl is None:
            return self._default_answer(request)
        self._approval_ctrl.begin(request, on_resolve=_resolve)
        while not future.done():
            try:
                return await asyncio.wait_for(asyncio.shield(future), timeout=_ABORT_POLL_S)
            except asyncio.TimeoutError:
                if self._state.abort_event.is_set():
                    future.cancel()
                    if self._approval_ctrl.is_active:
                        self._approval_ctrl.handle_key("escape")
                    return "0" if choice else False
        return future.result()

    @staticmethod
    def _default_answer(request: PromptRequest) -> Any:
        """Return the cancel answer for ``request`` (abort path)."""
        return "0" if request.get("type") == "choice" else False

    @staticmethod
    def _answer(request: PromptRequest, option_index: int) -> Any:
        """Map a 0-based option index to the answer value for ``request``."""
        if request.get("type") == "choice":
            labels = list(request.get("labels") or [])
            return str(option_index + 1) if 0 <= option_index < len(labels) else "0"
        return option_index == 0

    @staticmethod
    def _answer_chunk(request: PromptRequest, option_index: int) -> OutputChunk:
        """Format the settled prompt and answer for the conversation log."""
        from .modals.approval import format_prompt_answer

        if request.get("type") == "choice":
            labels = [str(label) for label in (request.get("labels") or [])]
            answer = labels[option_index] if 0 <= option_index < len(labels) else "skip"
            return format_prompt_answer(request, answer)
        return format_prompt_answer(request, "yes" if option_index == 0 else "no")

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
        if self._busy:
            self._state.enqueue_input(expanded, display=text)
            self._refresh_live()
        else:
            self._commit_item(render_user_prompt(text))
            self._job_queue.put_nowait(expanded)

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
        if self._busy and cmd_name in ("resume", "undo"):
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
            if self._busy:
                self._state.enqueue_input(result.prompt, display=result.prompt)
                self._refresh_live()
            else:
                self._commit_item(render_user_prompt(result.prompt))
                self._job_queue.put_nowait(result.prompt)
        if result.should_exit:
            self.exit()
        return True

    def _open_resume_picker(self) -> None:
        """Open an interactive OptionList menu to choose and hot-reload a saved session."""
        if self._busy:
            self._commit_item(OutputChunk("Cannot /resume while a turn is running.\n"))
            return
        ctx = self._current_slash_context()
        open_resume_picker(
            cwd=self._cwd or ctx.cwd,
            current_id=ctx.session_id,
            approval_ctrl=self._approval_ctrl,
            log=self.query_one(BlockLog),
            on_commit=self._commit_item,
            on_select=self._switch_session,
        )

    def _switch_session(self, session_id: str, *, notice: str = "") -> bool:
        """Load ``session_id``, update runtime state, and hot-reload the conversation log."""
        if self._busy:
            self._commit_item(OutputChunk("Cannot /resume while a turn is running.\n"))
            return False

        switched = switch_session(
            cwd=self._cwd or self._make_slash_context().cwd,
            session_id=session_id,
            state=self._state,
            log=self.query_one(BlockLog),
            banner=self._banner,
            approval_ctrl=self._approval_ctrl,
            on_commit=self._commit_item,
            on_session_changed=self._on_session_changed,
            notice=notice,
        )
        if switched is None:
            return False

        session, transcript = switched
        self._session = session
        self._on_transcript = session.append_transcript
        self._initial_items.clear()
        self._transcript = transcript
        self._live = transcript.live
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
            task = asyncio.create_task(asyncio.to_thread(_pbcopy, text))
            self._clipboard_tasks.add(task)
            task.add_done_callback(self._clipboard_tasks.discard)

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
            if self._busy:
                self._state.abort_event.set()
            self._approval_ctrl.handle_key("escape")
            return
        if self._busy:
            self._state.abort_event.set()
        else:
            self.exit()

    def action_steer_queued(self) -> None:
        """Promote any queued user prompts into the mid-turn steer queue."""
        if not self._busy:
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
    run_turn: Callable[[str, Wire], Awaitable[None]],
    make_slash_context: Callable[[], SlashContext],
    initial_output: OutputChunk | str = "",
    initial_transcript: list[TranscriptItem] | None = None,
    on_transcript: Callable[[TranscriptItem], None] | None = None,
    poll_due: Callable[[], list[str]] | None = None,
    slash_registry: SlashRegistry | None = None,
    cwd: Path | None = None,
    session: Session | None = None,
    on_session_changed: Callable[[Session], None] | None = None,
) -> None:
    """Launch the interactive Textual REPL on its own event loop."""
    os.environ.setdefault("TEXTUAL_DISABLE_KITTY_KEY", "1")
    app = AgentApp(
        state,
        run_turn,
        make_slash_context,
        initial_output,
        initial_transcript,
        on_transcript,
        poll_due,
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
