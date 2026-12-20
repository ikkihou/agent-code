"""Unified diff rendering and semantic diff line roles for all frontends."""

from __future__ import annotations

import difflib

from rich.markup import escape

from .theme import style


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
    """Resolve a diff line to a Rich inline style through the theme."""
    return style(diff_line_role(line))
