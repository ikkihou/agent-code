"""Terminal color palette shared by the console and TUI frontends.

Deliberately free of any UI toolkit import: both the headless console writer and the
Textual frontend render with these tokens, so the palette must stay a leaf module.
Textual-specific theming lives in :mod:`agent_code.ui.theme` and builds on top of it.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Palette:
    """Color tokens shared between Python Rich renderers and ``styles/default.tcss``."""

    # Chrome surfaces and borders
    bg: str = "#0d1117"
    surface: str = "#121721"
    panel: str = "#181f2c"
    line: str = "#232c3d"
    line_strong: str = "#344156"

    # Foreground hierarchy
    fg: str = "#e2e8f0"
    muted: str = "#8b98ad"
    faint: str = "#596579"

    # Accents
    accent: str = "#6cb6ff"
    accent_alt: str = "#b49bff"

    # Semantic indicators
    success: str = "#7ee787"
    warning: str = "#f2cc60"
    error: str = "#ff7b72"
    info: str = "#79c0ff"

    # Badges, selection, and prompt echo
    on_accent: str = "#0b0f16"
    selection: str = "#264063"
    echo: str = "#1e2738"

    def css_variables(self) -> dict[str, str]:
        """Export custom CSS variables not already covered by Textual's standard Theme slots."""
        variables = asdict(self)
        for key in ("bg", "fg", "accent", "accent_alt", "success", "warning", "error"):
            variables.pop(key, None)
        return {key.replace("_", "-"): value for key, value in variables.items()}


PALETTE = Palette()
