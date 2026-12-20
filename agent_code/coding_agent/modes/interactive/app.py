"""Textual REPL application: pure UI layer driven by one-way AgentSession events."""

from __future__ import annotations

import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import OptionList

from ....llm import ABORT_POLL_S
from ....presentation import (
    OutputChunk,
    TranscriptItem,
    TranscriptSink,
    WireEvent,
    render_live,
)
from ...core.agent_session import (
    AgentSession,
    SessionEvent,
    SessionExitRequested,
    SessionPickRequested,
    SessionStateChanged,
    SessionSwitched,
    WireBatch,
)
from ...core.session_manager import Session
from ...core.state import PromptRequest
from .chrome.panels import LivePanel, QuestionLine, StatusBar, StatusInfo
from .input.completer import CompletionSource
from .input.completion_menu import CompletionController
from .input.paste import PasteCache
from .input.prompt import PromptInput
from .modals.approval import ApprovalController, format_prompt_answer
from .modals.session_picker import open_resume_picker
from .selection import SelectionScreen
from .theme import AGENT_THEME
from .transcript.block_log import BlockLog


class AgentApp(App[None]):
    """Interactive Textual REPL frontend."""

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
        agent_session: AgentSession,
        initial_output: OutputChunk | str = "",
    ) -> None:
        super().__init__()
        self.register_theme(AGENT_THEME)
        self.theme = AGENT_THEME.name

        self._agent_session = agent_session
        self._paste_cache = PasteCache()
        self._transcript = TranscriptSink()
        self._live = self._transcript.live
        self._completion_ctrl: CompletionController | None = None
        self._approval_ctrl: ApprovalController | None = None
        self._clipboard_tasks: set[asyncio.Task[None]] = set()

        self._banner: OutputChunk | None = None
        self._initial_items: list[TranscriptItem] = self._agent_session.take_initial_transcript()
        if initial_output:
            banner = (
                OutputChunk(initial_output) if isinstance(initial_output, str) else initial_output
            )
            self._banner = banner
            self._initial_items.insert(0, banner)

        self._agent_session.subscribe(self._on_session_event)

    @property
    def agent_session(self) -> AgentSession:
        """Return the headless AgentSession backing this UI."""
        return self._agent_session

    @property
    def session(self) -> Session | None:
        """Return the currently active session, if any."""
        return self._agent_session.session

    def compose(self) -> ComposeResult:
        """Compose the vertical stack of REPL widgets."""
        with Vertical():
            yield BlockLog(id="log")
            yield LivePanel(id="live")
            yield QuestionLine(id="question")
            yield OptionList(id="completion")
            with Vertical(id="prompt-card"):
                yield PromptInput(id="prompt")
                yield StatusInfo(self._agent_session.state, id="status-info")
            yield StatusBar(self._agent_session.state, self._agent_session.cwd, id="status")

    def get_default_screen(self) -> Screen[None]:
        """Use a screen with scroll-aware drag selection for the log."""
        return SelectionScreen(id="_default")

    def on_mount(self) -> None:
        """Initialize controllers, replay initial history after layout, and start the session loop."""
        self.call_after_refresh(self._replay_initial_items)

        self._prompt = self.query_one(PromptInput)
        menu = self.query_one(OptionList)
        question_line = self.query_one(QuestionLine)

        self._completion_ctrl = CompletionController(
            CompletionSource(self._agent_session.slash_registry, self._agent_session.cwd),
            menu,
            self._prompt,
        )
        self._approval_ctrl = ApprovalController(
            self._live,
            question_line,
            menu,
            on_change=self._on_approval_changed,
        )

        self._prompt.completion_handler = self._completion_ctrl.handle_key
        self._prompt.prompt_key_handler = self._approval_ctrl.handle_key
        self._prompt.paste_cache = self._paste_cache
        self._prompt.set_permission_mode(self._agent_session.state.permission_mode)
        self._prompt.focus()
        self.set_terminal_cursor(True)

        self._agent_session.state.asker = self._ask
        self._agent_session.schedule_wire_drain = self.call_after_refresh
        self._agent_session.start()
        self.set_interval(0.12, self._tick_spinner)
        if self._agent_session.has_cron:
            self.set_interval(1.0, self._agent_session.poll_cron)

    # ---- One-way SessionEvent subscriber & UI refresh -----------------------

    def _on_session_event(self, event: SessionEvent) -> None:
        """React to one-way events emitted by AgentSession."""
        if isinstance(event, WireBatch):
            self._handle_batch(event.events)
        elif isinstance(event, SessionSwitched):
            self._on_session_switched(event)
        elif isinstance(event, SessionPickRequested):
            self._open_resume_picker(event.cwd, event.current_id)
        elif isinstance(event, SessionStateChanged):
            self._live.queued_prompts = list(event.queued_prompts)
            self._live.steering_prompts = list(event.steering_prompts)
            self._refresh_live()
            self._sync_status()
        elif isinstance(event, SessionExitRequested):
            self.exit()

    def _handle_batch(self, batch: list[WireEvent]) -> None:
        """Fold a wire event batch through TranscriptSink and update UI widgets."""
        if not self.is_running:
            return
        for item in self._transcript.handle_batch(batch):
            self._commit_item(item)
        self.query_one(BlockLog).update_streaming_text(self._live.streaming_text())
        self._refresh_live()
        self._sync_status()

    def _commit_item(self, item: TranscriptItem) -> None:
        """Persist ``item`` to the session sidecar and mount it into BlockLog."""
        self._agent_session.record_transcript(item)
        if not self.is_running:
            return
        self.query_one(BlockLog).append_item(item)

    def _on_session_switched(self, event: SessionSwitched) -> None:
        """Reset UI TranscriptSink and replay the switched session into BlockLog."""
        self._initial_items.clear()
        self._transcript = TranscriptSink()
        self._live = self._transcript.live
        if self._approval_ctrl is not None:
            self._approval_ctrl._live = self._live
        if not self.is_running:
            return
        log = self.query_one(BlockLog)
        log.clear_blocks()
        if self._banner is not None:
            log.append_item(self._banner)
        for item in event.replay_items:
            log.append_item(item)
        log.append_item(event.notice)
        self._refresh_live()
        self._sync_status()

    def _replay_initial_items(self) -> None:
        """Mount the startup banner and resumed transcript items without re-persisting them."""
        if not self._initial_items:
            return
        log = self.query_one(BlockLog)
        for item in self._initial_items:
            log.append_item(item)
        self._initial_items.clear()

    def _tick_spinner(self) -> None:
        """Advance the LiveArea spinner frame while a turn is active."""
        if self._live.turn_active:
            self._live.spinner_frame += 1
            self._refresh_live()

    def _refresh_live(self) -> None:
        """Re-render the LivePanel widget."""
        if not self.is_running:
            return
        queued, steering = self._agent_session.state.pending_prompts_snapshot()
        self._live.queued_prompts = queued
        self._live.steering_prompts = steering
        try:
            live_panel = self.query_one(LivePanel)
        except Exception:
            return
        width = live_panel.content_size.width or max(self.size.width - 4, 1)
        live_panel.update(render_live(self._live, max(width, 1), time.monotonic()))

    def _sync_status(self) -> None:
        """Sync the PromptInput mode class, status panel, and bottom status line."""
        if not self.is_running:
            return
        try:
            self.query_one(PromptInput).set_permission_mode(
                self._agent_session.state.permission_mode
            )
            self.query_one(StatusInfo).refresh_status()
            self.query_one(StatusBar).refresh_status()
        except Exception:
            return

    # ---- Interactive approval & choice prompts ------------------------------

    async def _ask(self, request: PromptRequest) -> Any:
        """Await the user's answer to ``request``, racing the abort signal.

        The approval menu resolves a ``Future`` from the UI loop; an abort set elsewhere
        (a tool, a hook, an external signal) dismisses the modal and settles the default.
        """
        abort_event = self._agent_session.state.abort_event
        if abort_event.is_set():
            return self._default_answer(request)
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
                return await asyncio.wait_for(asyncio.shield(future), timeout=ABORT_POLL_S)
            except asyncio.TimeoutError:
                if abort_event.is_set():
                    future.cancel()
                    if self._approval_ctrl.is_active:
                        self._approval_ctrl.handle_key("escape")
                    return self._default_answer(request)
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
        if request.get("type") == "choice":
            labels = [str(label) for label in (request.get("labels") or [])]
            answer = labels[option_index] if 0 <= option_index < len(labels) else "skip"
            return format_prompt_answer(request, answer)
        return format_prompt_answer(request, "yes" if option_index == 0 else "no")

    def _on_approval_changed(self) -> None:
        """Refresh UI panels when an approval prompt opens or resolves."""
        self._refresh_live()
        self._sync_status()

    def _open_resume_picker(self, cwd: Path, current_id: str | None) -> None:
        """Open an interactive OptionList menu to choose and hot-reload a saved session."""
        if self._agent_session.busy:
            self._commit_item(OutputChunk("Cannot /resume while a turn is running.\n"))
            return
        open_resume_picker(
            cwd=cwd,
            current_id=current_id,
            approval_ctrl=self._approval_ctrl,
            log=self.query_one(BlockLog),
            on_commit=self._commit_item,
            on_select=self._agent_session.switch_session,
        )

    # ---- User input events --------------------------------------------------

    def _submit_text(self, text: str) -> None:
        """Expand any paste placeholders and submit the user text to AgentSession."""
        stripped = text.strip()
        if not stripped:
            return
        expanded = None if stripped.startswith("/") else self._paste_cache.expand(stripped)
        self._agent_session.submit_text(stripped, expanded=expanded)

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
        self._agent_session.abort()

    def action_abort_or_quit(self) -> None:
        """Copy selected text, abort an active turn, or exit the REPL when idle."""
        if self._copy_selection():
            return
        if self._approval_ctrl is not None and self._approval_ctrl.is_active:
            if self._agent_session.busy:
                self._agent_session.abort()
            self._approval_ctrl.handle_key("escape")
            return
        if self._agent_session.busy:
            self._agent_session.abort()
        else:
            self.exit()

    def action_steer_queued(self) -> None:
        """Promote any queued user prompts into the mid-turn steer queue."""
        self._agent_session.steer_queued()

    def action_cycle_mode(self) -> None:
        """Cycle to the next permission mode and refresh the status bar."""
        self._agent_session.cycle_permission_mode()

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
    agent_session: AgentSession,
    initial_output: OutputChunk | str = "",
) -> None:
    """Launch the interactive Textual REPL on its own event loop."""
    os.environ.setdefault("TEXTUAL_DISABLE_KITTY_KEY", "1")
    app = AgentApp(agent_session, initial_output=initial_output)
    try:
        app.run(inline=False, inline_no_clear=True)
    finally:
        agent_session.stop()
        agent_session.state.asker = None
