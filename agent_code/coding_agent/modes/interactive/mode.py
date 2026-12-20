"""Interactive-mode composition: build the headless session and launch the Textual app."""

from __future__ import annotations

from pathlib import Path

from ....llm import create_provider, estimate_messages_tokens
from ....presentation import Wire, build_banner
from ...core.agent import run_agent
from ...core.agent_session import AgentSession
from ...core.compaction import ContextBudget, resolve_window
from ...core.scheduler import CronScheduler
from ...core.session_manager import Session, bind_session_preferences
from ...core.slash import SlashContext, SlashRegistry, default_slash_registry
from ...core.state import RuntimeState
from ...core.system_prompt import build_system_prompt
from ...core.tools import default_tools
from .app import run_interactive_shell
from .transcript.block_log import BLOCK_GUTTER


def run_interactive_mode(
    cwd: Path,
    *,
    provider: str,
    model: str,
    base_url: str | None,
    max_steps: int,
    permission_mode: str,
    session: Session | None,
    context_window: int = 0,
) -> None:
    """Assemble runtime state for the interactive REPL and run the Textual frontend."""
    scheduler = CronScheduler(cwd)
    slash_registry: SlashRegistry = default_slash_registry()
    system_prompt = build_system_prompt(cwd)

    active_session = session or Session.create(cwd)
    budget = ContextBudget(resolve_window(provider, override=context_window))
    if active_session.history:
        budget.reset(estimate_messages_tokens(active_session.history))
    state = RuntimeState(
        permission_mode=permission_mode,
        model=model,
        provider=provider,
        scheduler=scheduler,
        context_budget=budget,
    )
    bind_session_preferences(state, active_session)
    tools = default_tools()

    def on_session_changed(new_session: Session) -> None:
        nonlocal active_session
        active_session = new_session
        bind_session_preferences(state, active_session)

    async def run_turn(line: str, wire: Wire) -> None:
        # Fresh provider per turn: providers must not be cached across event loops.
        turn_provider = create_provider(state.provider, state.model, base_url)
        await run_agent(
            line,
            turn_provider,
            tools,
            state=state,
            max_steps=max_steps,
            cwd=cwd,
            session=active_session,
            system_prompt=system_prompt,
            wire=wire,
            budget=state.context_budget,
        )

    def make_slash_context() -> SlashContext:
        return SlashContext(
            cwd=cwd,
            permission_mode=state.permission_mode,
            model=state.model,
            provider=state.provider,
            session_id=active_session.session_id,
            state=state,
            registry=slash_registry,
            context_window=context_window,
        )

    initial_output = build_banner(cwd, provider, model, base_url, gutter=BLOCK_GUTTER)
    agent_session = AgentSession(
        state,
        run_turn,
        make_slash_context,
        initial_transcript=active_session.replay_items(),
        on_transcript=lambda item: active_session.append_transcript(item),
        poll_due=scheduler.poll_due,
        slash_registry=slash_registry,
        cwd=cwd,
        session=active_session,
        on_session_changed=on_session_changed,
    )
    run_interactive_shell(agent_session, initial_output=initial_output)
