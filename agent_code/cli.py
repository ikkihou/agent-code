"""CLI entrypoint: resolve settings/session and dispatch to print or interactive mode."""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

import typer
from rich.console import Console

from .coding_agent import PERMISSION_MODES, Session
from .coding_agent.modes import run_interactive_mode, run_print_mode
from .llm import load_settings

console = Console()
app = typer.Typer(add_completion=False)

DEFAULT_PERMISSION_MODE = "default"


def _settings_default_pair() -> tuple[str, str]:
    """Return ``(provider, model)`` from settings.json's default_provider, if declared."""
    settings = load_settings()
    name = settings.default_provider
    if name is None:
        return "", ""
    provider = settings.providers.get(name)
    if provider is None or provider.default_model is None:
        return name, ""
    return name, provider.default_model


def _resolve_preferences(
    session: Session | None,
    provider: str | None,
    model: str | None,
    permission_mode: str | None,
) -> tuple[str, str, str]:
    """Resolve provider, model, and permission mode.

    Precedence: CLI flags > saved session preferences > settings.json defaults.
    The saved/flag model may carry its provider as ``provider/model``; the bare
    fallback provider is ``mock`` (usable without any settings entry).
    """
    saved = session.preferences if session is not None else None
    saved_model = (saved or {}).get("model") or ""
    saved_provider = ""

    if "/" in saved_model and not model:
        saved_provider, _, saved_model = saved_model.partition("/")

    settings_provider, settings_model = _settings_default_pair()

    resolved_provider = provider or saved_provider or settings_provider or "mock"
    resolved_model = model or saved_model or settings_model
    resolved_mode = (
        permission_mode or (saved or {}).get("permission_mode") or DEFAULT_PERMISSION_MODE
    )
    if resolved_mode not in PERMISSION_MODES:
        resolved_mode = DEFAULT_PERMISSION_MODE
    return resolved_provider, resolved_model, resolved_mode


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


@app.callback(invoke_without_command=True)
def main_command(
    prompt: str = typer.Argument("", help="Prompt to send to the agent."),
    cwd: Path = typer.Option(Path.cwd(), "--cwd", "-C"),
    provider: str | None = typer.Option(None, "--provider"),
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
    resolved_provider, resolved_model, resolved_permission_mode = _resolve_preferences(
        session, provider, model, permission_mode
    )

    text = prompt.strip()
    if text:
        asyncio.run(
            run_print_mode(
                text,
                cwd=resolved_cwd,
                provider_name=resolved_provider,
                model=resolved_model,
                base_url=base_url,
                max_steps=max_steps,
                permission_mode=resolved_permission_mode,
                session=session,
                context_window=context_window,
            )
        )
        return

    run_interactive_mode(
        resolved_cwd,
        provider=resolved_provider,
        model=resolved_model,
        base_url=base_url,
        max_steps=max_steps,
        permission_mode=resolved_permission_mode,
        session=session,
        context_window=context_window,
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
