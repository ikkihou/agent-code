"""Tests for the frontend-agnostic output layer: palette decoupling and Markdown rendering."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import asdict

from pygments.styles.monokai import MonokaiStyle

from agent_code import output as output_module
from agent_code.output import (
    _PYGMENTS_COLOR_MAP,
    _markdown_consoles,
    markdown_fragments,
)
from agent_code.palette import PALETTE

_HEX_RE = re.compile(r"#[0-9a-fA-F]{6}")

_CODE_SAMPLE = """# Heading

Inline `code` and **bold** text.

```python
import os
from dataclasses import dataclass


@dataclass
class Box:
    \"\"\"Doc string.\"\"\"

    size: int = 0

    def grow(self, by: int) -> int:
        # comment
        return self.size + by
```

```bash
git commit -m "hello" && echo $HOME
```
"""


def _palette_colors() -> set[str]:
    return {value.lower() for value in asdict(PALETTE).values()}


def test_output_layer_does_not_import_the_ui_toolkit() -> None:
    """``agent_code.output`` and ``agent_code.palette`` stay usable without Textual."""
    code = (
        "import sys\n"
        "import agent_code.output\n"
        "import agent_code.palette\n"
        "loaded = sorted(m for m in sys.modules if m.split('.')[0] in {'textual', 'agent_code.ui'})\n"
        "assert not loaded, loaded\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=False
    )
    assert result.returncode == 0, result.stderr


def test_pygments_color_map_covers_monokai_and_only_targets_palette_colors() -> None:
    """Every colour a future Pygments release adds must be mapped onto the palette."""
    monokai_colors = {
        match.lower()
        for spec in MonokaiStyle.styles.values()
        for match in _HEX_RE.findall(str(spec))
    }
    assert monokai_colors <= set(_PYGMENTS_COLOR_MAP)
    assert set(_PYGMENTS_COLOR_MAP.values()) <= _palette_colors()


def test_markdown_rendering_emits_only_palette_colors() -> None:
    """Code highlighting, headings, and inline code never leak off-palette hexes."""
    fragments = markdown_fragments(_CODE_SAMPLE, width=70)
    used = {match.lower() for style, _ in fragments for match in _HEX_RE.findall(style)}
    assert used
    assert not used - _palette_colors()
    assert any(
        PALETTE.panel == match.lower() for style, _ in fragments for match in _HEX_RE.findall(style)
    )


def test_markdown_console_is_reused_per_width() -> None:
    """Markdown rendering reuses one Console per wrap width instead of building a new one."""
    _markdown_consoles.clear()
    markdown_fragments("hello **world**", width=61)
    console = _markdown_consoles[61]
    markdown_fragments("hello **again**", width=61)
    assert _markdown_consoles[61] is console
    assert list(_markdown_consoles) == [61]


def test_markdown_console_cache_is_bounded() -> None:
    """Resizing the terminal must not grow the Console cache without bound."""
    _markdown_consoles.clear()
    for width in range(40, 40 + output_module._MD_CONSOLE_CACHE_LIMIT + 4):
        markdown_fragments("x", width=width)
    assert len(_markdown_consoles) <= output_module._MD_CONSOLE_CACHE_LIMIT
