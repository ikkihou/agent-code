"""CLI entrypoint supporting both one-shot execution and the interactive Textual REPL."""

from __future__ import annotations

import asyncio
import os
import sys
import threading
from collections.abc import Callable
from pathlib import Path

import typer
from rich.console import Console
from rich.markup import escape

from .agent import build_system_prompt, run_agent
from .approval import render_diff
from .context import ContextBudget, estimate_messages_tokens, resolve_window
from .model import create_provider
from .output import OutputChunk, TranscriptItem, chunk_to_text
from .runtime import PERMISSION_MODES, RuntimeState
from .scheduler import CronScheduler
from .session import Session, format_sessions_table
from .slash import SlashContext, SlashRegistry, default_slash_registry, dispatch_slash
from .tools import default_tools
from .ui.app import run_interactive_shell
from .ui.chrome.banner import build_banner
from .ui.transcript.block_log import BLOCK_GUTTER
from .ui.transcript.events import render_user_prompt
from .ui.transcript.sink import TranscriptSink
from .wire import (
    CommandPreview,
    ContextCompacted,
    DiffPreview,
    Line,
    PromptEcho,
    TextDelta,
    ToolCallCompleted,
    ToolCallStarted,
    TurnEnded,
    TurnStarted,
    Wire,
    WireEvent,
)

console = Console()
app = typer.Typer(add_completion=False)

DEFAULT_MODEL = "workbuddy/auto"
DEFAULT_PERMISSION_MODE = "default"


def _resolve_preferences(
    session: Session | None,
    model: str | None,
    permission_mode: str | None,
) -> tuple[str, str]:
    """Resolve model and permission mode from CLI flags, saved session state, or defaults."""
    saved = session.preferences if session is not None else None
    resolved_model = model or (saved or {}).get("model") or DEFAULT_MODEL
    resolved_mode = (
        permission_mode or (saved or {}).get("permission_mode") or DEFAULT_PERMISSION_MODE
    )
    if resolved_mode not in PERMISSION_MODES:
        resolved_mode = DEFAULT_PERMISSION_MODE
    return resolved_model, resolved_mode


def _bind_session_preferences(state: RuntimeState, session: Session) -> None:
    """Persist ``state`` preferences into ``session`` on change and write the initial value."""
    state.on_preferences_changed = lambda: session.save_preferences(
        permission_mode=state.permission_mode,
        model=state.model,
    )
    session.save_preferences(permission_mode=state.permission_mode, model=state.model)


def render_header(cwd: Path, provider: str, model: str, base_url: str | None) -> None:
    """Print the startup banner to the terminal for one-shot mode."""
    console.print(chunk_to_text(build_banner(cwd, provider, model, base_url)), end="")


class _ConsoleWireSink:
    """Synchronous wire consumer that prints events directly to the terminal."""

    def __init__(self, on_transcript: Callable[[TranscriptItem], None] | None = None) -> None:
        self._on_transcript = on_transcript
        self._transcript = TranscriptSink() if on_transcript is not None else None

    def send(self, events: list[WireEvent]) -> None:
        """Render a batch of wire events to the console and record transcript items."""
        if self._transcript is not None and self._on_transcript is not None:
            for item in self._transcript.handle_batch(events):
                self._on_transcript(item)
        for event in events:
            if isinstance(event, TextDelta):
                console.print(event.text, markup=False, highlight=False, end="")
            elif isinstance(event, Line):
                console.print(event.text, highlight=False)
            elif isinstance(event, PromptEcho):
                console.print(f"> {event.text}", markup=False, highlight=False)
            elif isinstance(event, ToolCallStarted):
                console.print(
                    f"tool_call: {event.name} {event.args_preview}",
                    markup=False,
                    highlight=False,
                )
            elif isinstance(event, ToolCallCompleted):
                suffix = (
                    f" ({event.outcome})"
                    if event.outcome
                    else (" (error)" if event.is_error else "")
                )
                console.print(f"✓ {event.name}{suffix}", markup=False, highlight=False)
            elif isinstance(event, DiffPreview):
                console.print(f"\nDiff for {escape(event.path)}:", markup=True, highlight=False)
                console.print(
                    render_diff(event.old, event.new, event.path),
                    markup=True,
                    highlight=False,
                )
            elif isinstance(event, CommandPreview):
                console.print(f"\nCommand: {event.command}", markup=False, highlight=False)
            elif isinstance(event, ContextCompacted):
                console.print(f"[dim]{event.describe()}[/dim]")


def _create_console_wire(
    on_transcript: Callable[[TranscriptItem], None] | None = None,
) -> Wire:
    """Create a Wire connected to a synchronous ``_ConsoleWireSink``."""
    wire = Wire()
    wire.sink = _ConsoleWireSink(on_transcript).send
    return wire


def run_once(
    prompt: str,
    cwd: Path,
    provider_name: str,
    model: str,
    base_url: str | None,
    max_steps: int,
    permission_mode: str,
    *,
    session: Session | None = None,
    system_prompt: str | None = None,
    signal: threading.Event | None = None,
    scheduler: CronScheduler | None = None,
    context_window: int = 0,
) -> None:
    """Execute a single prompt turn in the terminal and exit."""
    render_header(cwd, provider_name, model, base_url)
    if session is not None:
        suffix = " (resumed)" if session.resumed else ""
        console.print(f"[dim]session: {session.session_id}{suffix}[/dim]")
    provider = create_provider(provider_name, model, base_url)
    budget = ContextBudget(resolve_window(provider_name, override=context_window))
    state = RuntimeState(
        permission_mode=permission_mode,
        model=model,
        provider=provider_name,
        abort_event=signal if signal is not None else threading.Event(),
        scheduler=scheduler,
        context_budget=budget,
    )
    wire = _create_console_wire(session.append_transcript if session is not None else None)
    if session is not None:
        _bind_session_preferences(state, session)
        session.append_transcript(render_user_prompt(prompt))
    wire.send(TurnStarted())
    try:
        asyncio.run(
            run_agent(
                prompt,
                provider,
                default_tools(),
                state=state,
                max_steps=max_steps,
                cwd=cwd,
                session=session,
                system_prompt=system_prompt,
                wire=wire,
                budget=budget,
            )
        )
    finally:
        wire.send(TurnEnded())


def _resolve_session(
    cwd: Path,
    *,
    continue_latest: bool,
    resume_id: str | None,
) -> Session | None:
    """Load an existing session when ``--continue`` or ``--resume`` is passed."""
    if continue_latest:
        session = Session.load_latest(cwd)
        if session is None:
            console.print("[red]No earlier session found, cannot --continue.[/red]")
            raise typer.Exit(code=1)
        return session
    if resume_id:
        session = Session.load_by_id(cwd, resume_id)
        if session is None:
            console.print(f"[red]session not found: {resume_id}[/red]")
            raise typer.Exit(code=1)
        return session
    return None


def _run_oneshot_input(
    line: str,
    *,
    cwd: Path,
    provider: str,
    model: str,
    base_url: str | None,
    max_steps: int,
    permission_mode: str,
    session: Session | None,
    system_prompt: str,
    scheduler: CronScheduler,
    slash_registry: SlashRegistry,
    context_window: int,
) -> None:
    """Execute one user input line in one-shot CLI mode (slash command or agent turn)."""
    slash_result = dispatch_slash(
        line,
        SlashContext(
            cwd=cwd,
            permission_mode=permission_mode,
            model=model,
            provider=provider,
            session_id=session.session_id if session else None,
            registry=slash_registry,
            context_window=context_window,
        ),
    )
    if slash_result.handled:
        if slash_result.choose_session and not slash_result.message:
            console.print(format_sessions_table(cwd))
        elif slash_result.message:
            if slash_result.spans:
                console.print(
                    chunk_to_text(
                        OutputChunk(str(slash_result.message), spans=slash_result.spans)
                    )
                )
            else:
                console.print(slash_result.message)
        if not slash_result.should_query:
            return
        target_prompt = slash_result.prompt
    else:
        target_prompt = line

    active_session = session or Session.create(cwd)
    run_once(
        target_prompt,
        cwd,
        provider,
        model,
        base_url,
        max_steps,
        permission_mode,
        session=active_session,
        system_prompt=system_prompt,
        scheduler=scheduler,
        context_window=context_window,
    )


@app.callback(invoke_without_command=True)
def main_command(
    prompt: str = typer.Argument("", help="Prompt to send to the agent."),
    cwd: Path = typer.Option(Path.cwd(), "--cwd", "-C"),
    provider: str = typer.Option("anthropic", "--provider"),
    model: str | None = typer.Option(None, "--model"),
    base_url: str | None = typer.Option(None, "--base-url"),
    max_steps: int = typer.Option(0, "--max-steps", help="Maximum steps per turn (0 = unlimited)."),
    permission_mode: str | None = typer.Option(
        None,
        "--permission-mode",
        help="Permission mode: default, plan, fullAccess",
    ),
    resume: str | None = typer.Option(None, "--resume", help="resume the given session id"),
    continue_: bool = typer.Option(
        False,
        "--continue",
        "-c",
        help="resume the latest session in cwd",
    ),
    context_window: int = typer.Option(
        0,
        "--context-window",
        help="Model context window in tokens (0 = provider default / env)",
    ),
) -> None:
    """Run ``agent-code`` in one-shot mode (when ``prompt`` is given) or interactive REPL mode."""
    resolved_cwd = cwd.resolve()
    session = _resolve_session(resolved_cwd, continue_latest=continue_, resume_id=resume)
    resolved_model, resolved_permission_mode = _resolve_preferences(session, model, permission_mode)

    scheduler = CronScheduler(resolved_cwd)
    scheduler.start()
    slash_registry = default_slash_registry()
    system_prompt = build_system_prompt(cwd)

    text = prompt.strip()
    if text:
        _run_oneshot_input(
            text,
            cwd=resolved_cwd,
            provider=provider,
            model=resolved_model,
            base_url=base_url,
            max_steps=max_steps,
            permission_mode=resolved_permission_mode,
            session=session,
            system_prompt=system_prompt,
            scheduler=scheduler,
            slash_registry=slash_registry,
            context_window=context_window,
        )
        return

    active_session = session or Session.create(resolved_cwd)
    budget = ContextBudget(resolve_window(provider, override=context_window))
    if active_session.history:
        budget.reset(estimate_messages_tokens(active_session.history))
    state = RuntimeState(
        permission_mode=resolved_permission_mode,
        model=resolved_model,
        provider=provider,
        scheduler=scheduler,
        context_budget=budget,
    )
    _bind_session_preferences(state, active_session)
    tools = default_tools()

    def on_session_changed(new_session: Session) -> None:
        nonlocal active_session
        active_session = new_session
        _bind_session_preferences(state, active_session)

    def run_turn(line: str, wire: Wire) -> None:
        # Fresh provider per turn: providers must not be cached across event loops.
        turn_provider = create_provider(state.provider, state.model, base_url)
        asyncio.run(
            run_agent(
                line,
                turn_provider,
                tools,
                state=state,
                max_steps=max_steps,
                cwd=resolved_cwd,
                session=active_session,
                system_prompt=system_prompt,
                wire=wire,
                budget=state.context_budget,
            )
        )

    def make_slash_context() -> SlashContext:
        return SlashContext(
            cwd=resolved_cwd,
            permission_mode=state.permission_mode,
            model=state.model,
            provider=state.provider,
            session_id=active_session.session_id,
            state=state,
            registry=slash_registry,
            context_window=context_window,
        )

    initial_output = build_banner(
        resolved_cwd, provider, resolved_model, base_url, gutter=BLOCK_GUTTER
    )
    run_interactive_shell(
        state,
        run_turn,
        make_slash_context,
        initial_output,
        initial_transcript=active_session.replay_items(),
        on_transcript=lambda item: active_session.append_transcript(item),
        drain_pending=scheduler.drain_pending,
        slash_registry=slash_registry,
        cwd=resolved_cwd,
        session=active_session,
        on_session_changed=on_session_changed,
    )


def _ensure_utf8_stdio() -> None:
    """Reconfigure stdout/stderr and child ``PYTHONIOENCODING`` to UTF-8."""
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if reconfigure is None:
            continue
        try:
            reconfigure(encoding="utf-8", errors="replace")
        except ValueError, OSError:
            continue
    os.environ.setdefault("PYTHONIOENCODING", "utf-8")


def main() -> None:
    """CLI console script entrypoint."""
    _ensure_utf8_stdio()
    app()


if __name__ == "__main__":
    main()
