"""User confirmation and single-choice prompt routing (REPL asker or CLI typer fallback)."""

from __future__ import annotations

import asyncio
import difflib
from io import StringIO
from typing import Any

import typer
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.text import Text

from .runtime import PromptRequest, RuntimeState
from .theme import style


async def _ask_user(state: RuntimeState, request: PromptRequest, fallback: Any) -> Any:
    """Route a prompt request through the REPL's injected asker or fall back to typer."""
    if state.asker is not None:
        return await state.asker(request)
    return await asyncio.to_thread(fallback)


def _approval_header(label: str) -> str:
    """Format the one-line header indicating which tool is waiting for approval."""
    return f"⏸ {label} — waiting for approval"


def render_diff(old: str, new: str, path: str, *, markup: bool = True) -> str:
    """Generate a unified diff between ``old`` and ``new``, optionally wrapped in Rich markup."""
    diff_lines = difflib.unified_diff(
        old.splitlines(keepends=True),
        new.splitlines(keepends=True),
        fromfile=f"a/{path}",
        tofile=f"b/{path}",
    )
    formatted: list[str] = []
    for raw_line in diff_lines:
        line = raw_line.rstrip()
        if not markup:
            formatted.append(line)
        elif line.startswith("---") or line.startswith("+++"):
            formatted.append(f"[bold]{escape(line)}[/bold]")
        elif line.startswith("-"):
            formatted.append(f"[red]{escape(line)}[/red]")
        elif line.startswith("+"):
            formatted.append(f"[green]{escape(line)}[/green]")
        elif line.startswith("@@"):
            formatted.append(f"[cyan]{escape(line)}[/cyan]")
        else:
            formatted.append(escape(line))
    return "\n".join(formatted)


def diff_line_role(line: str) -> str:
    """Return the semantic role for a unified diff or preview line."""
    if line.startswith("---") or line.startswith("+++"):
        return "diff.meta"
    if line.startswith("+"):
        return "diff.add"
    if line.startswith("-"):
        return "diff.remove"
    if line.startswith("@@"):
        return "diff.hunk"
    if line.startswith("⏸"):
        return "diff.waiting"
    if line.startswith(("╭", "│", "╰")):
        return "diff.box"
    return "diff.context"


def diff_line_style(line: str) -> str:
    """Return the Rich inline style for a unified diff or preview line."""
    return style(diff_line_role(line))


async def confirm_edit(state: RuntimeState, path: str, detail: str = "") -> bool:
    """Prompt the user to approve a file write or edit."""
    message = f"Apply this edit to {path}?"
    return bool(
        await _ask_user(
            state,
            {
                "type": "confirm",
                "message": message,
                "default": False,
                "header": _approval_header(f"diff {path}"),
                "detail": detail,
            },
            lambda: typer.confirm(message, default=False),
        )
    )


async def confirm_command(state: RuntimeState, command: str) -> bool:
    """Prompt the user to approve a shell command execution."""
    return bool(
        await _ask_user(
            state,
            {
                "type": "confirm",
                "message": "Run this command?",
                "default": False,
                "header": _approval_header(f"bash {command[:60]}"),
                "detail": command,
            },
            lambda: typer.confirm("Run this command?", default=False),
        )
    )


async def confirm_tool_use(state: RuntimeState, tool_name: str, detail: str) -> bool:
    """Prompt the user to approve an external tool call (such as web_fetch or web_search)."""
    message = f"Allow {tool_name}: {detail}?"
    return bool(
        await _ask_user(
            state,
            {
                "type": "confirm",
                "message": message,
                "default": False,
                "header": _approval_header(tool_name),
            },
            lambda: typer.confirm(message, default=False),
        )
    )


def _render_plan_panel(plan_summary: str) -> str:
    """Render ``plan_summary`` inside a plain-text Rich Panel."""
    buffer = StringIO()
    Console(file=buffer, no_color=True).print(
        Panel(
            Text(plan_summary or "(empty plan_summary)"),
            title="Plan",
            border_style="blue",
        )
    )
    return buffer.getvalue()


async def confirm_plan(state: RuntimeState, plan_summary: str) -> bool:
    """Display the proposed plan and prompt the user for approval to exit plan mode."""
    panel = _render_plan_panel(plan_summary)
    message = "Approve this plan and exit plan mode?"

    def prompt_cli_confirm() -> bool:
        typer.echo(panel, nl=False)
        return typer.confirm(message, default=False)

    return bool(
        await _ask_user(
            state,
            {
                "type": "confirm",
                "message": message,
                "default": False,
                "body": panel,
            },
            prompt_cli_confirm,
        )
    )


async def prompt_single_choice(state: RuntimeState, question: str, labels: list[str]) -> str | None:
    """Prompt the user to pick one option from ``labels``; return the chosen label or None."""

    def prompt_cli_choice() -> str:
        console = Console()
        console.print(f"\n? {question}", markup=False, highlight=False)
        for index, label in enumerate(labels, 1):
            console.print(f"  {index}. {label}", markup=False, highlight=False)
        console.print("  0. Skip / Other", markup=False, highlight=False)
        return typer.prompt("Choice", default="0")

    try:
        choice = await _ask_user(
            state,
            {
                "type": "choice",
                "question": question,
                "labels": labels,
                "default": 0,
            },
            prompt_cli_choice,
        )
        idx = int(choice)
        if 1 <= idx <= len(labels):
            return labels[idx - 1]
        return None
    except ValueError, typer.Abort:
        return None
