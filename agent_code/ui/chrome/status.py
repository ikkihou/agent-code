"""Bottom status bar: Git status probe, fragment assembly, and Rich ``Text`` rendering."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path

from rich.text import Text

from ...context import ratio_bar
from ...output import StyleAndText
from ...runtime import RuntimeState
from ...theme import style
from .textfit import (
    clip_fragments,
    display_path,
    middle_truncate,
    visible_width,
)

_MODE_LABELS: dict[str, str] = {
    "default": "default",
    "plan": "plan",
    "fullAccess": "full access",
}

_MODE_TOKENS: dict[str, str] = {
    "default": "mode.default",
    "plan": "mode.plan",
    "fullAccess": "mode.full",
}

_STATUS_COLORS: dict[str, str] = {
    "mode.default": style("status.mode.default"),
    "mode.plan": style("status.mode.plan"),
    "mode.full": style("status.mode.full"),
    "seg.branch.dirty": style("status.branch.dirty"),
    "seg.branch": style("status.branch"),
    "seg.project": style("status.project"),
    "seg.cwd": style("status.cwd"),
    "seg.model": style("status.model"),
    "seg.provider": style("status.provider"),
    "seg.sep": style("status.sep"),
    "seg.ctx": style("status.ctx"),
    "ctx.hot": style("status.ctx.hot"),
    "ctx.critical": style("status.ctx.critical"),
}
_STATUS_FG = style("status.fg")

_CWD_MAX_CELLS = 40


@dataclass(frozen=True)
class GitInfo:
    """Current Git branch name and tracked dirty state."""

    branch: str | None = None
    dirty: bool = False


def _parse_branch(header: str) -> str | None:
    """Extract the branch name from a ``git status --porcelain=v1 --branch`` header line."""
    if not header.startswith("## "):
        return None
    name = header[3:].split("...", 1)[0].strip()
    if name.startswith("No commits yet on "):
        name = name.removeprefix("No commits yet on ").strip()
    if not name or name.startswith("HEAD "):
        return None
    return name


def read_git(cwd: Path | None, *, timeout: float = 0.4) -> GitInfo:
    """Query the current Git branch and dirty flag in ``cwd``, degrading to empty on failure."""
    if cwd is None:
        return GitInfo()
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain=v1", "--branch", "--untracked-files=no"],
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            check=False,
        )
    except OSError, subprocess.SubprocessError, ValueError:
        return GitInfo()
    if result.returncode != 0:
        return GitInfo()

    lines = result.stdout.splitlines()
    branch = _parse_branch(lines[0]) if lines else None
    dirty = any(line.strip() for line in lines[1:])
    return GitInfo(branch=branch, dirty=dirty)


def _format_token_count(tokens: int) -> str:
    """Format a token count compactly (e.g. ``131072`` -> ``"131K"``, ``950`` -> ``"0.9K"``)."""
    if tokens >= 100_000 or tokens % 1000 == 0:
        return f"{tokens // 1000}K"
    return f"{tokens / 1000:.1f}K"


def _toolbar_style(token: str) -> str:
    """Wrap a semantic segment token in the status bar's class prefix."""
    return f"class:bottom-toolbar class:{token}"


def _cwd_fragments(cwd: Path) -> list[StyleAndText]:
    """Build styled path fragments with the leaf project directory highlighted."""
    text = middle_truncate(display_path(cwd), _CWD_MAX_CELLS)
    cut = max(text.rfind("/"), text.rfind("\\"))
    if cut < 0:
        return [(_toolbar_style("seg.project"), text)]
    prefix, name = text[: cut + 1], text[cut + 1 :]
    fragments: list[StyleAndText] = [(_toolbar_style("seg.cwd"), prefix)]
    if name:
        fragments.append((_toolbar_style("seg.project"), name))
    return fragments


def _context_fragments(state: RuntimeState) -> list[StyleAndText]:
    """Build context budget progress bar fragments when a live budget is present."""
    budget = state.context_budget
    if budget is None:
        return []
    snap = budget.snapshot()
    if snap.usage_ratio >= 0.9:
        token = "ctx.critical"
    elif snap.should_compact or snap.usage_ratio >= 0.7:
        token = "ctx.hot"
    else:
        token = "seg.ctx"
    bar = ratio_bar(snap.usage_ratio, width=10)
    return [(_toolbar_style(token), f"  {bar} ({_format_token_count(snap.window_tokens)})")]


def _model_fragments(state: RuntimeState) -> list[StyleAndText]:
    """Build right-aligned ``provider/model`` fragments."""
    fragments: list[StyleAndText] = []
    if state.provider:
        fragments.append((_toolbar_style("seg.provider"), state.provider))
        fragments.append((_toolbar_style("seg.sep"), "/"))
    fragments.append((_toolbar_style("seg.model"), state.model))
    return fragments


def _align_segments(
    left: list[StyleAndText],
    right: list[StyleAndText],
    width: int,
) -> list[StyleAndText]:
    """Join ``left`` and ``right`` fragment lists, right-aligning ``right`` within ``width``."""
    if width <= 0:
        return [*left, (_toolbar_style("seg.gap"), "  "), *right]

    left_width = visible_width(left)
    right_width = visible_width(right)
    if left_width >= width:
        return clip_fragments(left, width)

    gap = width - left_width - right_width
    if gap >= 1:
        return [*left, (_toolbar_style("seg.gap"), " " * gap), *right]

    room = width - left_width - 1
    if room <= 0:
        return left
    return [*left, (_toolbar_style("seg.gap"), " "), *clip_fragments(right, room)]


def bottom_toolbar(
    state: RuntimeState,
    *,
    cwd: Path | None = None,
    git: GitInfo | None = None,
    width: int = 0,
) -> list[StyleAndText]:
    """Build styled text fragments for the bottom status bar."""
    mode_key = state.permission_mode if state.permission_mode in _MODE_LABELS else "default"
    mode = _MODE_LABELS[mode_key]
    mode_token = _MODE_TOKENS[mode_key]

    left: list[StyleAndText] = [(_toolbar_style(mode_token), f" {mode} ")]
    if cwd is not None:
        left.append((_toolbar_style("seg.sep"), " "))
        left.append((_toolbar_style("seg.sep"), "│"))
        left.append((_toolbar_style("seg.sep"), " "))
        left.extend(_cwd_fragments(cwd))
    if git is not None and git.branch:
        left.append((_toolbar_style("seg.branch"), f"  git:{git.branch}"))
        if git.dirty:
            left.append((_toolbar_style("seg.branch.dirty"), "*"))
    left.extend(_context_fragments(state))

    return _align_segments(left, _model_fragments(state), width)


def _append_context_segment(text: Text, piece: str, base_color: str) -> None:
    """Render the context progress bar ``[####------] 42% (100K)`` with two-tone gauge colors."""
    open_idx = piece.find("[")
    close_idx = piece.find("]", open_idx + 1)
    if open_idx < 0 or close_idx < 0:
        text.append(piece, style=base_color)
        return
    text.append(piece[:open_idx], style=base_color)
    text.append("[", style=style("status.ctx.bracket"))
    inside = piece[open_idx + 1 : close_idx]
    filled = inside.count("#")
    empty = len(inside) - filled
    if filled > 0:
        text.append("#" * filled, style=f"bold {base_color}")
    if empty > 0:
        text.append("-" * empty, style=style("status.ctx.bracket"))
    text.append("]", style=style("status.ctx.bracket"))
    tail = piece[close_idx + 1 :]
    paren_idx = tail.find("(")
    if paren_idx >= 0:
        text.append(tail[:paren_idx], style=f"bold {base_color}")
        text.append(tail[paren_idx:], style=style("status.ctx.detail"))
    else:
        text.append(tail, style=base_color)


def render_status(
    state: RuntimeState,
    *,
    cwd: Path | None = None,
    git: GitInfo | None = None,
    width: int = 0,
) -> Text:
    """Render the bottom status bar into a Rich ``Text`` object."""
    text = Text()
    for kind, piece in bottom_toolbar(state, cwd=cwd, git=git, width=width):
        color = _STATUS_FG
        is_ctx = False
        for token, token_color in _STATUS_COLORS.items():
            if token in kind:
                color = token_color
                is_ctx = token in ("seg.ctx", "ctx.hot", "ctx.critical")
                break
        if is_ctx:
            _append_context_segment(text, piece, color.removeprefix("bold "))
        else:
            text.append(piece, style=color)
    return text
