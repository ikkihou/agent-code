"""Color palette and Textual theme definition for the agent REPL."""

from __future__ import annotations

from dataclasses import asdict, dataclass

from textual.theme import Theme

THEME_NAME = "agent-code"


@dataclass(frozen=True)
class Palette:
    """Color tokens shared between Python Rich renderers and ``styles/default.tcss``."""

    # Chrome surfaces and borders
    bg: str = "#11141a"
    surface: str = "#161a21"
    panel: str = "#1b2028"
    line: str = "#242b35"
    line_strong: str = "#333d4b"

    # Foreground hierarchy
    fg: str = "#c9d1dc"
    muted: str = "#7b8694"
    faint: str = "#59626e"

    # Accents
    accent: str = "#79b8d8"
    accent_alt: str = "#a394cc"

    # Semantic indicators
    success: str = "#83b98d"
    warning: str = "#d2ae72"
    error: str = "#d97b73"
    info: str = "#8ea7c4"

    # Badges, selection, and prompt echo
    on_accent: str = "#0d1014"
    selection: str = "#243447"
    echo: str = "#2c3542"

    def css_variables(self) -> dict[str, str]:
        """Export custom CSS variables not already covered by Textual's standard Theme slots."""
        variables = asdict(self)
        for key in ("bg", "fg", "accent", "accent_alt", "success", "warning", "error"):
            variables.pop(key, None)
        return {key.replace("_", "-"): value for key, value in variables.items()}


PALETTE = Palette()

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
