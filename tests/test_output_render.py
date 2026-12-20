"""Tests for the frontend-agnostic output layer: palette decoupling and Markdown rendering."""

from __future__ import annotations

import re
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

from pygments.styles.monokai import MonokaiStyle
from rich.style import Style

from agent_code.presentation import (
    PALETTE,
    TOKENS,
    OutputChunk,
    Span,
    markdown_fragments,
    style,
)
from agent_code.presentation import (
    output as output_module,
)
from agent_code.presentation.output import _PYGMENTS_COLOR_MAP, _markdown_consoles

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
    """``agent_code.presentation`` stays usable without Textual."""
    code = (
        "import sys\n"
        "import agent_code.presentation\n"
        "loaded = sorted(\n"
        "    m for m in sys.modules\n"
        "    if m.split('.')[0] == 'textual'\n"
        "    or m == 'agent_code.coding_agent.modes'\n"
        "    or m.startswith('agent_code.coding_agent.modes.')\n"
        ")\n"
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


def test_markdown_block_chunks_are_trimmed_to_their_content() -> None:
    """Standalone block constructs must not carry Rich's separator or padding blank lines.

    Every transcript paragraph renders as its own Markdown document, so Rich's leading
    blank line before a code fence/list/quote/table (plus the trailing padding inside
    fenced code) would stack with the previous block's blank row and show two blank lines.
    """
    for text in (
        "```python\nx = 1\n```\n\n",
        "- a\n- b\n\n",
        "> quote\n\n",
        "| a | b |\n|---|---|\n| 1 | 2 |\n\n",
    ):
        rendered = "".join(piece for _, piece in markdown_fragments(text, width=40))
        assert rendered, text
        assert not rendered.startswith("\n"), text
        assert rendered.endswith("\n") and not rendered.endswith("\n\n"), text


def test_markdown_keeps_blank_lines_inside_a_code_block() -> None:
    """Trimming only removes edge padding, never blank lines inside the content."""
    rendered = "".join(
        piece for _, piece in markdown_fragments("```python\na\n\nb\n```\n\n", width=40)
    )
    lines = [line.strip() for line in rendered.split("\n")]
    assert lines[0] == "a"
    assert lines[1] == ""
    assert lines[2] == "b"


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


def test_every_theme_role_resolves_to_a_valid_style() -> None:
    """Every role in the single theme table must produce a parseable Rich style."""
    for role in TOKENS:
        parsed = Style.parse(style(role))
        assert isinstance(parsed, Style)


def test_unknown_theme_role_fails_fast() -> None:
    """A missing role is a programming error, not a silent default."""
    import pytest

    with pytest.raises(KeyError):
        style("tool.mark.nope")


def test_python_renderers_have_no_hex_literals() -> None:
    """Styling lives in theme.py; renderer modules must not hardcode hex colors."""
    hex_re = re.compile(r"#[0-9a-fA-F]{6}")
    root = Path(output_module.__file__).parent.parent
    offenders: list[str] = []
    for subtree in (
        root / "presentation",
        root / "coding_agent" / "modes" / "interactive",
    ):
        for path in subtree.rglob("*.py"):
            if path.name == "theme.py":
                continue
            if path == root / "presentation" / "output.py":
                continue  # owns the Pygments colour remap table
            if hex_re.search(path.read_text(encoding="utf-8")):
                offenders.append(str(path.relative_to(root)))
    assert offenders == []


def test_palette_is_only_referenced_by_theme_modules() -> None:
    """Backend/renderer modules go through ``agent_code.presentation.theme``, not ``PALETTE`` directly."""
    root = Path(output_module.__file__).parent.parent
    allowed = {
        "presentation/theme.py",
        "presentation/__init__.py",
        "coding_agent/modes/interactive/theme.py",
    }
    offenders: list[str] = []
    for path in root.rglob("*.py"):
        rel = path.relative_to(root).as_posix()
        if rel in allowed:
            continue
        if "PALETTE" in path.read_text(encoding="utf-8"):
            offenders.append(rel)
    assert offenders == []


def test_output_chunk_spans_roundtrip_through_transcript() -> None:
    """Spans survive JSONL serialization and resolve back to themed fragments."""
    from agent_code.coding_agent.core.session_manager import (
        _parse_transcript_item,
        _serialize_transcript_item,
    )

    chunk = OutputChunk(
        "hello\n",
        spans=(Span("hello", "accent"), Span("\n")),
        full_width=True,
    )
    record = _serialize_transcript_item(chunk)
    assert record is not None
    assert record["spans"] == [["accent", "hello"], ["", "\n"]]
    restored = _parse_transcript_item(record)
    assert isinstance(restored, OutputChunk)
    assert restored.spans == chunk.spans
    assert restored.full_width is True
