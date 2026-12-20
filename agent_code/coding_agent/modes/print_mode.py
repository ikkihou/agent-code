"""One-shot print mode: dispatch one prompt (or slash command) and render it to the console."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

from rich.console import Console
from rich.markup import escape

from ...llm import create_provider
from ...presentation import (
    CommandPreview,
    ContextCompacted,
    DiffPreview,
    Line,
    OutputChunk,
    PromptEcho,
    TextDelta,
    ToolCallCompleted,
    ToolCallStarted,
    TranscriptItem,
    TranscriptSink,
    TurnEnded,
    TurnStarted,
    Wire,
    WireEvent,
    build_banner,
    chunk_to_text,
    render_diff,
    render_user_prompt,
)
from ..core.agent import run_agent
from ..core.compaction import ContextBudget, resolve_window
from ..core.scheduler import CronScheduler
from ..core.session_manager import (
    Session,
    bind_session_preferences,
    format_sessions_table,
)
from ..core.slash import (
    SlashContext,
    SlashRegistry,
    default_slash_registry,
    dispatch_slash,
)
from ..core.state import RuntimeState
from ..core.system_prompt import build_system_prompt
from ..core.tools import default_tools

console = Console()


def render_header(cwd: Path, provider: str, model: str, base_url: str | None) -> None:
    """Print the startup banner to the terminal for one-shot mode."""
    console.print(chunk_to_text(chunk=build_banner(cwd, provider, model, base_url)), end="")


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


async def _run_once(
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
        scheduler=scheduler,
        context_budget=budget,
    )
    wire = _create_console_wire(session.append_transcript if session is not None else None)
    if session is not None:
        bind_session_preferences(state, session)
        session.append_transcript(render_user_prompt(prompt))
    wire.send(TurnStarted())
    try:
        await run_agent(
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
    finally:
        wire.send(TurnEnded())


async def run_print_mode(
    line: str,
    *,
    cwd: Path,
    provider_name: str,
    model: str,
    base_url: str | None,
    max_steps: int,
    permission_mode: str,
    session: Session | None,
    context_window: int = 0,
) -> None:
    """Execute one user input line in one-shot mode (slash command or agent turn)."""
    scheduler = CronScheduler(cwd)
    slash_registry: SlashRegistry = default_slash_registry()
    system_prompt = build_system_prompt(cwd)
    slash_result = dispatch_slash(
        line,
        SlashContext(
            cwd=cwd,
            permission_mode=permission_mode,
            model=model,
            provider=provider_name,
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
    await _run_once(
        target_prompt,
        cwd,
        provider_name,
        model,
        base_url,
        max_steps,
        permission_mode,
        session=active_session,
        system_prompt=system_prompt,
        scheduler=scheduler,
        context_window=context_window,
    )
