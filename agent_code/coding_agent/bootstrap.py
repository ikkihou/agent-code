"""Headless runtime composition shared by interactive and print modes."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path

from agent_code.agent import ToolRegistry
from agent_code.llm import create_provider, estimate_messages_tokens
from agent_code.presentation import Wire

from .core.agent import run_agent
from .core.compaction import ContextBudget, resolve_window
from .core.scheduler import CronScheduler
from .core.session_manager import Session, bind_session_preferences
from .core.slash import SlashContext, SlashRegistry, default_slash_registry
from .core.state import RuntimeState
from .core.system_prompt import build_system_prompt
from .core.tools import default_tools


@dataclass
class RuntimeBundle:
    """Headless runtime services assembled for one frontend mode."""

    cwd: Path
    state: RuntimeState
    session: Session
    budget: ContextBudget
    tools: ToolRegistry
    scheduler: CronScheduler
    slash_registry: SlashRegistry
    system_prompt: str
    context_window: int
    base_url: str | None


def create_runtime(
    cwd: Path,
    *,
    provider: str,
    model: str,
    permission_mode: str,
    base_url: str | None,
    session: Session | None,
    context_window: int = 0,
    reset_budget: bool = True,
) -> RuntimeBundle:
    """Assemble runtime state, session, tools, and slash registry for a mode."""
    scheduler = CronScheduler(cwd)
    slash_registry: SlashRegistry = default_slash_registry()
    system_prompt = build_system_prompt(cwd)
    active_session = session or Session.create(cwd)
    budget = ContextBudget(resolve_window(provider, override=context_window))
    if reset_budget and active_session.history:
        budget.reset(estimate_messages_tokens(active_session.history))
    state = RuntimeState(
        permission_mode=permission_mode,
        model=model,
        provider=provider,
        scheduler=scheduler,
        context_budget=budget,
    )
    bind_session_preferences(state, active_session)
    return RuntimeBundle(
        cwd=cwd,
        state=state,
        session=active_session,
        budget=budget,
        tools=default_tools(),
        scheduler=scheduler,
        slash_registry=slash_registry,
        system_prompt=system_prompt,
        context_window=context_window,
        base_url=base_url,
    )


def switch_session(runtime: RuntimeBundle, session: Session) -> None:
    """Hot-swap the active session and rebind persisted preferences."""
    runtime.session = session
    bind_session_preferences(runtime.state, session)


def build_slash_context(runtime: RuntimeBundle) -> SlashContext:
    """Build the slash-command context for the current runtime state and session."""
    state = runtime.state
    return SlashContext(
        cwd=runtime.cwd,
        permission_mode=state.permission_mode,
        model=state.model,
        provider=state.provider,
        session_id=runtime.session.session_id,
        state=state,
        registry=runtime.slash_registry,
        context_window=runtime.context_window,
    )


def turn_runner(
    runtime: RuntimeBundle,
    *,
    max_steps: int,
) -> Callable[[str, Wire], Awaitable[None]]:
    """Return an async turn callback that creates a fresh provider per turn."""

    async def run_turn(line: str, wire: Wire) -> None:
        # Fresh provider per turn: providers must not be cached across event loops.
        state = runtime.state
        turn_provider = create_provider(state.provider, state.model, runtime.base_url)
        await run_agent(
            line,
            turn_provider,
            runtime.tools,
            state=state,
            max_steps=max_steps,
            cwd=runtime.cwd,
            session=runtime.session,
            system_prompt=runtime.system_prompt,
            wire=wire,
            budget=runtime.budget,
        )

    return run_turn
