"""Single source of truth for colors and semantic style roles.

This is a leaf module: it must not import Textual (or any UI toolkit). Both the
one-shot console frontend and the Textual REPL resolve styles through :data:`THEME`,
so a theme change happens in exactly one place.

- :class:`Palette` holds the raw hex primitives.
- :data:`TOKENS` maps a semantic *role* (``"tool.mark.ok"``, ``"diff.add"``, ...) to the
  palette slots and attributes that express it.
- :func:`style` resolves a role to a Rich inline style string, and is the only function
  renderers should call to turn a role into something drawable.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import asdict, dataclass
from functools import cache
from typing import Literal

PaletteSlot = Literal[
    "bg",
    "surface",
    "panel",
    "line",
    "line_strong",
    "fg",
    "muted",
    "faint",
    "accent",
    "accent_alt",
    "blue",
    "success",
    "warning",
    "error",
    "info",
    "on_accent",
    "selection",
    "echo",
]


@dataclass(frozen=True)
class Palette:
    """Color tokens shared between Python Rich renderers and ``styles/default.tcss``.

    Tuned to the Gruvbox Dark Soft palette: warm charcoal canvas, cream foreground,
    golden yellow accent, and aqua/green highlights.
    """

    # Chrome surfaces and borders
    bg: str = "#32302f"
    surface: str = "#32302f"
    panel: str = "#3c3836"
    line: str = "#3c3836"
    line_strong: str = "#504945"

    # Foreground hierarchy
    fg: str = "#ebdbb2"
    muted: str = "#bdae93"
    faint: str = "#a89984"

    # Accents
    accent: str = "#fabd2f"
    accent_alt: str = "#8ec07c"
    blue: str = "#83a598"

    # Semantic indicators
    success: str = "#b8bb26"
    warning: str = "#d79921"
    error: str = "#fb4934"
    info: str = "#8ec07c"

    # Badges, selection, cursor, and prompt echo
    on_accent: str = "#282828"
    selection: str = "#504945"
    echo: str = "#504945"
    cursor: str = "#fbf1c7"

    def css_variables(self) -> dict[str, str]:
        """Export custom CSS variables not already covered by Textual's standard Theme slots."""
        variables = asdict(self)
        for key in ("bg", "fg", "accent", "accent_alt", "success", "warning", "error"):
            variables.pop(key, None)
        return {key.replace("_", "-"): value for key, value in variables.items()}


@dataclass(frozen=True)
class StyleToken:
    """A semantic style expressed as palette slots plus text attributes."""

    fg: PaletteSlot | None = None
    bg: PaletteSlot | None = None
    bold: bool = False
    italic: bool = False
    underline: bool = False
    dim: bool = False


# Roles are the app's semantic vocabulary. Renderers pass a role, never a hex value.
# Keep names dotted and grouped by surface so ``rg 'role='`` reads like a UI outline.
TOKENS: dict[str, StyleToken] = {
    # Generic foregrounds
    "fg": StyleToken(fg="fg"),
    "fg.bold": StyleToken(fg="fg", bold=True),
    "muted": StyleToken(fg="muted"),
    "muted.bold": StyleToken(fg="muted", bold=True),
    "muted.italic": StyleToken(fg="muted", italic=True),
    "faint": StyleToken(fg="faint"),
    "faint.italic": StyleToken(fg="faint", italic=True),
    "accent": StyleToken(fg="accent", bold=True),
    "accent.plain": StyleToken(fg="accent"),
    "accent.underline": StyleToken(fg="accent", bold=True, underline=True),
    "accent_alt": StyleToken(fg="accent_alt", bold=True),
    "accent_alt.plain": StyleToken(fg="accent_alt"),
    "success": StyleToken(fg="success"),
    "success.bold": StyleToken(fg="success", bold=True),
    "warning": StyleToken(fg="warning"),
    "warning.bold": StyleToken(fg="warning", bold=True),
    "warning.italic": StyleToken(fg="warning", italic=True),
    "error": StyleToken(fg="error"),
    "error.bold": StyleToken(fg="error", bold=True),
    "info": StyleToken(fg="info"),
    "info.bold": StyleToken(fg="info", bold=True),
    # Startup banner
    "banner.accent": StyleToken(fg="accent", bold=True),
    "banner.project": StyleToken(fg="accent", bold=True),
    "banner.model": StyleToken(fg="accent_alt", bold=True),
    "banner.label": StyleToken(fg="muted"),
    "banner.value": StyleToken(fg="fg"),
    "banner.hint.key": StyleToken(fg="warning", bold=True),
    "banner.hint": StyleToken(fg="muted"),
    "banner.noise": StyleToken(fg="faint"),
    "banner.rule": StyleToken(fg="line_strong"),
    "banner.logo.0": StyleToken(fg="accent", bold=True),
    "banner.logo.1": StyleToken(fg="info", bold=True),
    "banner.logo.2": StyleToken(fg="accent_alt", bold=True),
    # Status bar
    "status.mode.default": StyleToken(fg="blue"),
    "status.mode.plan": StyleToken(fg="blue"),
    "status.mode.full": StyleToken(fg="blue"),
    "status.branch.dirty": StyleToken(fg="warning", bold=True),
    "status.branch": StyleToken(fg="muted"),
    "status.project": StyleToken(fg="muted"),
    "status.cwd": StyleToken(fg="muted"),
    "status.model": StyleToken(fg="fg", bold=True),
    "status.provider": StyleToken(fg="muted"),
    "status.sep": StyleToken(fg="faint"),
    "status.ctx": StyleToken(fg="muted"),
    "status.ctx.hot": StyleToken(fg="warning", bold=True),
    "status.ctx.critical": StyleToken(fg="error", bold=True),
    "status.ctx.bracket": StyleToken(fg="faint"),
    "status.ctx.detail": StyleToken(fg="muted"),
    "status.fg": StyleToken(fg="fg"),
    # Live / spinner / preview
    "live.spinner": StyleToken(fg="accent", bold=True),
    "live.spinner.activity": StyleToken(fg="fg"),
    "live.spinner.sep": StyleToken(fg="faint"),
    "live.spinner.elapsed": StyleToken(fg="muted"),
    "live.spinner.hint": StyleToken(fg="faint"),
    "live.steer": StyleToken(fg="accent_alt", bold=True),
    "live.queued": StyleToken(fg="muted"),
    "live.preview": StyleToken(fg="muted"),
    "live.preview.sep": StyleToken(fg="faint"),
    "live.preview.hint": StyleToken(fg="faint"),
    "live.preview.box": StyleToken(fg="info"),
    # Diff + preview
    "diff.meta": StyleToken(fg="fg", bold=True),
    "diff.add": StyleToken(fg="success"),
    "diff.remove": StyleToken(fg="error"),
    "diff.hunk": StyleToken(fg="accent"),
    "diff.waiting": StyleToken(fg="warning", bold=True),
    "diff.box": StyleToken(fg="info"),
    "diff.context": StyleToken(fg="muted"),
    # Thinking blocks
    "thinking.mark": StyleToken(fg="accent_alt", bold=True),
    "thinking.label": StyleToken(fg="accent"),
    "thinking.duration": StyleToken(fg="faint"),
    "thinking.body": StyleToken(fg="muted"),
    # Tool call blocks
    "tool.mark.ok": StyleToken(fg="success", bold=True),
    "tool.mark.error": StyleToken(fg="error", bold=True),
    "tool.mark.declined": StyleToken(fg="warning", bold=True),
    "tool.mark.skipped": StyleToken(fg="warning", bold=True),
    "tool.name": StyleToken(fg="fg", bold=True),
    "tool.sep": StyleToken(fg="faint"),
    "tool.summary": StyleToken(fg="info"),
    "tool.suffix": StyleToken(fg="warning", italic=True),
    "tool.explore.arrow": StyleToken(fg="muted"),
    "tool.explore.label": StyleToken(fg="muted"),
    "tool.explore.count": StyleToken(fg="muted", bold=True),
    "tool.explore.error": StyleToken(fg="error", bold=True),
    # Step groups
    "step.mark": StyleToken(fg="accent_alt", bold=True),
    "step.empty": StyleToken(fg="muted"),
    "step.commands": StyleToken(fg="accent", bold=True),
    "step.edits": StyleToken(fg="accent_alt", bold=True),
    "step.thoughts": StyleToken(fg="muted", italic=True),
    "step.reads": StyleToken(fg="info"),
    "step.thinking": StyleToken(fg="muted", italic=True),
    "step.sep": StyleToken(fg="faint"),
    "step.tools": StyleToken(fg="accent", bold=True),
    "step.tools.error": StyleToken(fg="error", bold=True),
    "step.tools.warn": StyleToken(fg="warning", bold=True),
    # Expanded tool detail
    "detail.key": StyleToken(fg="info", bold=True),
    "detail.sep": StyleToken(fg="faint"),
    "detail.value": StyleToken(fg="fg"),
    "detail.value.alt": StyleToken(fg="accent_alt"),
    "detail.diff.label": StyleToken(fg="muted"),
    "detail.path": StyleToken(fg="accent", bold=True),
    "detail.command.prompt": StyleToken(fg="accent", bold=True),
    "detail.command": StyleToken(fg="fg", bold=True),
    "detail.args.label": StyleToken(fg="muted"),
    "detail.args.empty": StyleToken(fg="faint"),
    "result.label": StyleToken(fg="muted", bold=True),
    "result.label.error": StyleToken(fg="error", bold=True),
    "result": StyleToken(fg="muted"),
    "result.error": StyleToken(fg="error"),
    # Prompts / approval
    "prompt.key.yes": StyleToken(fg="success", bold=True),
    "prompt.key.no": StyleToken(fg="warning", bold=True),
    "prompt.key": StyleToken(fg="accent", bold=True),
    "prompt.option": StyleToken(fg="fg"),
    "prompt.answer.yes": StyleToken(fg="success", bold=True),
    "prompt.answer.no": StyleToken(fg="warning", bold=True),
    "prompt.answer": StyleToken(fg="accent", bold=True),
    "prompt.question.mark": StyleToken(fg="accent", bold=True),
    "prompt.question": StyleToken(fg="muted"),
    "prompt.question.line": StyleToken(fg="accent", bold=True),
    "prompt.arrow": StyleToken(fg="faint"),
    "prompt.token": StyleToken(fg="accent", bg="echo", bold=True),
    "prompt.echo.mark": StyleToken(fg="accent", bg="echo", bold=True),
    "prompt.echo": StyleToken(fg="fg", bg="echo"),
    # Slash command output
    "help.title": StyleToken(fg="accent", bold=True),
    "help.command": StyleToken(fg="accent", bold=True),
    "help.description": StyleToken(fg="muted"),
    # Completion menu
    "completion.insert": StyleToken(fg="accent", bold=True),
    "completion.meta": StyleToken(fg="muted"),
    # Markdown themes
    "md.h1": StyleToken(fg="accent", bold=True),
    "md.h2": StyleToken(fg="accent", bold=True),
    "md.h3": StyleToken(fg="accent_alt", bold=True),
    "md.h4": StyleToken(fg="fg", bold=True),
    "md.heading.marker": StyleToken(fg="accent", bold=True),
    "md.heading.h1": StyleToken(fg="accent", bold=True, underline=True),
    "md.heading.h2": StyleToken(fg="accent", bold=True),
    "md.h1.border": StyleToken(fg="line_strong"),
    "md.code": StyleToken(fg="accent", bg="panel", bold=True),
    "md.code_block": StyleToken(fg="fg", bg="panel"),
    "md.quote": StyleToken(fg="muted", italic=True),
    "md.quote.border": StyleToken(fg="accent"),
    "md.bullet": StyleToken(fg="accent", bold=True),
    "md.number": StyleToken(fg="accent", bold=True),
    "md.hr": StyleToken(fg="line_strong"),
    "md.link": StyleToken(fg="accent", bold=True),
    "md.link_url": StyleToken(fg="info", underline=True),
}


@dataclass(frozen=True)
class Theme:
    """Palette plus role table; the only object that knows how a role looks."""

    palette: Palette
    tokens: Mapping[str, StyleToken]

    def rich_style(self, role: str) -> str:
        """Resolve a semantic role to a Rich inline style string (raises on unknown role)."""
        token = self.tokens[role]
        parts: list[str] = []
        if token.bold:
            parts.append("bold")
        if token.italic:
            parts.append("italic")
        if token.underline:
            parts.append("underline")
        if token.dim:
            parts.append("dim")
        if token.fg:
            parts.append(getattr(self.palette, token.fg))
        if token.bg:
            parts.append(f"on {getattr(self.palette, token.bg)}")
        return " ".join(parts)

    def css_variables(self) -> dict[str, str]:
        """Forward the palette's custom Textual CSS variables."""
        return self.palette.css_variables()


PALETTE = Palette()
THEME = Theme(PALETTE, TOKENS)


@cache
def style(role: str) -> str:
    """Return the Rich style string for ``role`` (cached; ``Theme`` is immutable)."""
    return THEME.rich_style(role)


def css_variables() -> dict[str, str]:
    """Return custom Textual CSS variables derived from the shared palette."""
    return THEME.css_variables()
