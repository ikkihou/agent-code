"""Bottom status bar fragment assembly (mode · cwd · git · context usage · model)."""

from __future__ import annotations

from pathlib import Path

from ..context import ratio_bar
from ..output import StyleAndText
from ..runtime import RuntimeState
from .gitinfo import GitInfo
from .textfit import (
    clip_fragments,
    display_path,
    middle_truncate,
    visible_width,
)

_MODE_LABELS: dict[str, str] = {
    "default": "default",
    "acceptEdits": "accept edits",
    "plan": "plan",
    "fullAccess": "full access",
}

_MODE_TOKENS: dict[str, str] = {
    "default": "mode.default",
    "acceptEdits": "mode.edits",
    "plan": "mode.plan",
    "fullAccess": "mode.full",
}

_CWD_MAX_CELLS = 40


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
