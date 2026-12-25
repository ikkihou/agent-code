"""Textual theme definition for the agent REPL, built on the shared color palette."""

from __future__ import annotations

from textual.theme import Theme

from agent_code.presentation import PALETTE, Palette

__all__ = ["AGENT_THEME", "PALETTE", "THEME_NAME", "Palette"]

THEME_NAME = "agent-code"

AGENT_THEME = Theme(
    name=THEME_NAME,
    primary=PALETTE.accent,
    secondary=PALETTE.accent_alt,
    accent=PALETTE.accent,
    foreground=PALETTE.fg,
    background=PALETTE.bg,
    surface=PALETTE.surface,
    panel=PALETTE.panel,
    success=PALETTE.success,
    warning=PALETTE.warning,
    error=PALETTE.error,
    dark=True,
    variables=PALETTE.css_variables(),
)
