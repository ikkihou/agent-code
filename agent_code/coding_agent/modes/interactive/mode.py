"""Interactive-mode composition: build the headless session and launch the Textual app."""

from __future__ import annotations

from pathlib import Path

from agent_code.coding_agent import AgentSession, Session
from agent_code.coding_agent.bootstrap import (
    build_slash_context,
    create_runtime,
    switch_session,
    turn_runner,
)
from agent_code.presentation import build_banner

from .app import run_interactive_shell
from .layout import BLOCK_GUTTER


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
    runtime = create_runtime(
        cwd,
        provider=provider,
        model=model,
        permission_mode=permission_mode,
        base_url=base_url,
        session=session,
        context_window=context_window,
    )

    def on_session_changed(new_session: Session) -> None:
        switch_session(runtime, new_session)

    initial_output = build_banner(cwd, provider, model, base_url, gutter=BLOCK_GUTTER)
    agent_session = AgentSession(
        runtime.state,
        turn_runner(runtime, max_steps=max_steps),
        lambda: build_slash_context(runtime),
        initial_transcript=runtime.session.replay_items(),
        on_transcript=lambda item: runtime.session.append_transcript(item),
        poll_due=runtime.scheduler.poll_due,
        slash_registry=runtime.slash_registry,
        cwd=cwd,
        session=runtime.session,
        on_session_changed=on_session_changed,
    )
    run_interactive_shell(agent_session, initial_output=initial_output)
