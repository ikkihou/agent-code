"""Textual REPL application: thin shell coordinated by presenters and controller ports."""

from __future__ import annotations

import asyncio
import os
import time
from pathlib import Path

from textual import events
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Vertical
from textual.screen import Screen
from textual.widgets import OptionList

from ....presentation import OutputChunk, WireEvent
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
from .chrome.panels import LivePanel, QuestionLine, StatusBar, StatusInfo
from .input.completer import CompletionSource
from .input.completion_menu import CompletionController
from .input.key_router import PromptKeyRouter
from .input.paste import PasteCache
from .input.prompt import PromptInput
from .modals.modal_host import PromptModalHost
from .modals.session_picker import open_session_picker
from .presenters.prompt_coordinator import PromptCoordinator
from .presenters.session_presenter import SessionPresenter
from .presenters.status_presenter import StatusPresenter
from .selection import SelectionScreen
from .terminal import TerminalAdapter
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
        self._terminal = TerminalAdapter(self)
        self._paste_cache = PasteCache()
        banner: OutputChunk | None = None
        initial_items = agent_session.take_initial_transcript()
        if initial_output:
            banner = (
                OutputChunk(initial_output) if isinstance(initial_output, str) else initial_output
            )
            initial_items.insert(0, banner)
        self._presenter = SessionPresenter(
            agent_session,
            initial_items=initial_items,
            banner=banner,
        )
        self._prompt: PromptInput | None = None
        self._live_panel: LivePanel | None = None
        self._completion_source: CompletionSource | None = None
        self._completion_ctrl: CompletionController | None = None
        self._prompt_modal: PromptModalHost | None = None
        self._prompt_coordinator: PromptCoordinator | None = None
        self._status_presenter: StatusPresenter | None = None
        self._picker_tasks: set[asyncio.Task[None]] = set()

        self._agent_session.subscribe(self._on_session_event)

    @property
    def agent_session(self) -> AgentSession:
        """Return the headless AgentSession backing this UI."""
        return self._agent_session

    @property
    def session(self) -> Session | None:
        """Return the currently active session, if any."""
        return self._agent_session.session

    @property
    def session_presenter(self) -> SessionPresenter:
        """Return the presenter owning transcript and live viewport state."""
        return self._presenter

    @property
    def terminal(self) -> TerminalAdapter:
        """Return the terminal OS adapter."""
        return self._terminal

    @property
    def prompt_input(self) -> PromptInput:
        """Return the mounted prompt input widget."""
        if self._prompt is None:
            raise RuntimeError("prompt input is not mounted yet")
        return self._prompt

    @property
    def paste_cache(self) -> PasteCache:
        """Return the app's oversized paste cache."""
        return self._paste_cache

    @property
    def completion_controller(self) -> CompletionController:
        """Return the completion menu controller."""
        if self._completion_ctrl is None:
            raise RuntimeError("completion controller is not mounted yet")
        return self._completion_ctrl

    @property
    def prompt_modal(self) -> PromptModalHost:
        """Return the prompt modal host."""
        if self._prompt_modal is None:
            raise RuntimeError("prompt modal host is not mounted yet")
        return self._prompt_modal

    @property
    def prompt_coordinator(self) -> PromptCoordinator:
        """Return the prompt coordinator bridging core asks to the modal."""
        if self._prompt_coordinator is None:
            raise RuntimeError("prompt coordinator is not mounted yet")
        return self._prompt_coordinator

    def compose(self) -> ComposeResult:
        """Compose the vertical stack of REPL widgets."""
        with Vertical():
            yield BlockLog(id="log")
            yield LivePanel(id="live")
            yield QuestionLine(id="question")
            yield OptionList(id="prompt-menu")
            yield OptionList(id="completion")
            with Vertical(id="prompt-card"):
                yield PromptInput(id="prompt")
                yield StatusInfo(id="status-info")
            yield StatusBar(id="status")

    def get_default_screen(self) -> Screen[None]:
        """Use a screen with scroll-aware drag selection for the log."""
        return SelectionScreen(id="_default")

    async def on_event(self, event: events.Event) -> None:
        """Route input to an active modal before priority bindings or focus can consume it."""
        if not event.is_forwarded:
            modal = self._prompt_modal
            if modal is not None and modal.is_active:
                if isinstance(event, events.Paste):
                    event.stop()
                    event.prevent_default()
                    return
                if (
                    isinstance(event, events.Key)
                    and event.key != "ctrl+c"
                    and modal.handle_key(event.key)
                ):
                    event.stop()
                    event.prevent_default()
                    return
        await super().on_event(event)

    def on_mount(self) -> None:
        """Wire presenters/controllers to the mounted widgets and start the session loop."""
        log = self.query_one(BlockLog)
        self._presenter.attach_log(log)
        self.call_after_refresh(self._presenter.replay_initial)

        self._prompt = self.query_one(PromptInput)
        self._live_panel = self.query_one(LivePanel)
        completion_menu = self.query_one("#completion", OptionList)
        prompt_menu = self.query_one("#prompt-menu", OptionList)
        question_line = self.query_one(QuestionLine)

        self._completion_source = CompletionSource(
            self._agent_session.slash_registry,
            self._agent_session.cwd,
        )
        self._completion_ctrl = CompletionController(
            self._completion_source,
            completion_menu,
            self._prompt,
        )
        self._prompt_modal = PromptModalHost(
            question_line,
            prompt_menu,
            on_change=self._on_prompt_modal_changed,
        )
        self._prompt_coordinator = PromptCoordinator(
            self._agent_session.state,
            self._prompt_modal,
            self._presenter,
        )
        self._prompt_coordinator.install()

        self._prompt.key_router = PromptKeyRouter(
            self._prompt,
            modal=self._prompt_modal,
            completion=self._completion_ctrl,
            on_steer=self._agent_session.steer_queued,
        )
        self._prompt.paste_cache = self._paste_cache
        self._prompt.cursor_visibility_handler = self._terminal.set_cursor_visible
        self._prompt.input_blocked = lambda: (
            self._prompt_modal is not None and self._prompt_modal.is_active
        )
        self._prompt.set_permission_mode(self._agent_session.state.permission_mode)

        self._status_presenter = StatusPresenter(
            self._agent_session.state,
            self._agent_session.cwd,
        )
        self._status_presenter.attach(
            self.query_one(StatusInfo),
            self.query_one(StatusBar),
        )

        self._prompt.focus()
        self._terminal.set_cursor_visible(True)

        self._agent_session.schedule_wire_drain = self.call_after_refresh
        self._agent_session.start()
        self.set_interval(0.12, self._tick_spinner)
        if self._agent_session.has_cron:
            self.set_interval(1.0, self._agent_session.poll_cron)

    def shutdown(self) -> None:
        """Cancel background UI tasks and detach presenters before exit."""
        for task in list(self._picker_tasks):
            task.cancel()
        self._picker_tasks.clear()
        if self._prompt_coordinator is not None:
            self._prompt_coordinator.uninstall()
        if self._status_presenter is not None:
            self._status_presenter.close()
        if self._completion_ctrl is not None:
            self._completion_ctrl.close()
        self._terminal.close()

    # ---- One-way SessionEvent subscriber & UI refresh -----------------------

    def _on_session_event(self, event: SessionEvent) -> None:
        """React to one-way events emitted by AgentSession."""
        if isinstance(event, WireBatch):
            self.apply_wire_batch(event.events)
        elif isinstance(event, SessionSwitched):
            self._on_session_switched(event)
        elif isinstance(event, SessionPickRequested):
            self._schedule_resume_picker(event.cwd, event.current_id)
        elif isinstance(event, SessionStateChanged):
            self._presenter.set_pending_prompts(
                list(event.queued_prompts),
                list(event.steering_prompts),
            )
            self._refresh_live()
            self._sync_status()
        elif isinstance(event, SessionExitRequested):
            self.exit()

    def apply_wire_batch(self, batch: list[WireEvent]) -> None:
        """Fold a wire event batch through the session presenter and refresh chrome."""
        if not self.is_running:
            return
        self._presenter.handle_batch(batch)
        self._refresh_live()
        self._sync_status()

    def _on_session_switched(self, event: SessionSwitched) -> None:
        """Reset transcript state and replay the switched session into the log."""
        self._presenter.switch_session(event)
        if self._completion_source is not None:
            self._completion_source.invalidate_sessions()
        self._refresh_live()
        self._sync_status()

    def _tick_spinner(self) -> None:
        """Advance the LiveArea spinner frame while a turn is active."""
        if self._presenter.advance_spinner():
            self._refresh_live()

    def _refresh_live(self) -> None:
        """Re-render the LivePanel widget from the presenter's composed snapshot."""
        if not self.is_running or self._live_panel is None:
            return
        queued, steering = self._agent_session.state.pending_prompts_snapshot()
        self._presenter.set_pending_prompts(queued, steering)
        live_panel = self._live_panel
        width = live_panel.content_size.width or max(self.size.width - 4, 1)
        live_panel.show(self._presenter.render_live(max(width, 1), time.monotonic()))

    def _sync_status(self) -> None:
        """Sync the PromptInput mode class and status panels from the status presenter."""
        if not self.is_running:
            return
        if self._prompt is not None:
            self._prompt.set_permission_mode(self._agent_session.state.permission_mode)
        if self._status_presenter is not None:
            self._status_presenter.refresh()

    def _on_prompt_modal_changed(self) -> None:
        """Mirror modal state into the live viewport and hide competing overlays."""
        modal = self._prompt_modal
        if modal is not None and modal.is_active:
            if self._completion_ctrl is not None:
                self._completion_ctrl.hide()
            if self._prompt is not None:
                self._prompt.cancel_paste_burst()
            self._presenter.set_prompt_preview(modal.preview_lines)
        else:
            self._presenter.set_prompt_preview(None)
        self._refresh_live()
        self._sync_status()

    def _schedule_resume_picker(self, cwd: Path, current_id: str | None) -> None:
        """Check availability, cancel stale picker lookups, and open the async picker."""
        if self._agent_session.busy:
            self._presenter.append_notice(OutputChunk("Cannot /resume while a turn is running.\n"))
            return
        modal = self._prompt_modal
        if modal is None:
            return
        if modal.is_active:
            self._presenter.append_notice(
                OutputChunk("Cannot open session picker while another prompt is active.\n")
            )
            return
        for pending_task in list(self._picker_tasks):
            pending_task.cancel()
        self._picker_tasks.clear()
        task = asyncio.create_task(self._open_resume_picker(cwd, current_id, modal))
        self._picker_tasks.add(task)
        task.add_done_callback(self._picker_tasks.discard)

    async def _open_resume_picker(
        self,
        cwd: Path,
        current_id: str | None,
        modal: PromptModalHost,
    ) -> None:
        try:
            await open_session_picker(
                cwd=cwd,
                current_id=current_id,
                modal=modal,
                on_select=self._agent_session.switch_session,
                on_notice=self._presenter.append_notice,
                is_busy=lambda: self._agent_session.busy,
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            self._presenter.append_notice(OutputChunk(f"Resume picker failed: {exc}\n"))

    # ---- User input events --------------------------------------------------

    def submit_prompt(self, text: str) -> None:
        """Expand any paste placeholders and submit the user text to AgentSession."""
        stripped = text.strip()
        if not stripped:
            return
        expanded = None if stripped.startswith("/") else self._paste_cache.expand(stripped)
        self._agent_session.submit_text(stripped, expanded=expanded)

    def on_text_area_changed(self, _message: PromptInput.Changed) -> None:
        """Refresh autocomplete suggestions whenever the prompt text changes."""
        if self._prompt_modal is not None and self._prompt_modal.is_active:
            return
        if self._completion_ctrl is not None:
            self._completion_ctrl.request_refresh()

    def on_prompt_input_submitted(self, message: PromptInput.Submitted) -> None:
        """Record prompt history, submit the text, and clear the input editor."""
        is_prompt_active = self._prompt_modal is not None and self._prompt_modal.is_active
        if not is_prompt_active and message.text.strip():
            self.prompt_input.record_history(message.text)
        self.submit_prompt(message.text)
        self.prompt_input.load_text("")

    def on_prompt_input_abort(self, _message: PromptInput.Abort) -> None:
        """Handle Ctrl+C pressed inside PromptInput."""
        self.action_abort_or_quit()

    # ---- Terminal cursor & clipboard ----------------------------------------

    def copy_to_clipboard(self, text: str) -> None:
        """Copy ``text`` via OSC 52 and pipe to ``pbcopy`` on macOS."""
        super().copy_to_clipboard(text)
        self._terminal.copy_to_clipboard(text)

    def on_text_selected(self) -> None:
        """Notify the user that Ctrl+C copies the active mouse selection."""
        if self.is_headless or not self.screen.get_selected_text():
            return
        self.notify("Text selected — ctrl+c copies it", timeout=2)

    # ---- Key actions --------------------------------------------------------

    def action_escape_key(self) -> None:
        """Dismiss the active modal/completion menu or abort the running turn."""
        if self._prompt_modal is not None and self._prompt_modal.is_active:
            self._prompt_modal.handle_key("escape")
            return
        if self._completion_ctrl is not None and self._completion_ctrl.is_open:
            self._completion_ctrl.hide()
            return
        self._agent_session.abort()

    def action_abort_or_quit(self) -> None:
        """Copy selected text, abort an active turn, or exit the REPL when idle."""
        if self._terminal.copy_selection(self.screen):
            return
        if self._prompt_modal is not None and self._prompt_modal.is_active:
            if self._agent_session.busy:
                self._agent_session.abort()
            self._prompt_modal.handle_key("escape")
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
        self._presenter.toggle_latest_fold()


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
        app.shutdown()
        agent_session.stop()
        agent_session.state.asker = None


__all__ = ["AgentApp", "run_interactive_shell"]
