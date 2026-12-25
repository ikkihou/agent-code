"""Pure status view-models and fragment/Rich rendering for the REPL chrome."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from rich.text import Text

from agent_code.presentation import (
    StyleAndText,
    clip_fragments,
    display_path,
    middle_truncate,
    split_path,
    style,
    visible_width,
)

from ..modes import permission_mode_view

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


@dataclass(frozen=True)
class ContextView:
    """Immutable context-budget snapshot rendered by the status bar."""

    estimated_tokens: int
    usage_ratio: float
    should_compact: bool = False


@dataclass(frozen=True)
class StatusInfoView:
    """Immutable permission/model/provider view for the prompt status panel."""

    permission_mode: str
    model: str
    provider: str = ""


@dataclass(frozen=True)
class StatusView:
    """Immutable snapshot rendered by the bottom status line."""

    info: StatusInfoView
    cwd: Path | None = None
    git: GitInfo = GitInfo()
    context: ContextView | None = None


def _format_token_count(tokens: int) -> str:
    """Format a token count compactly (e.g. ``288000`` -> ``"288.0K"``)."""
    return f"{tokens / 1000:.1f}K"


def _cwd_fragments(cwd: Path) -> list[StyleAndText]:
    """Build styled path fragments with the leaf project directory highlighted."""
    text = middle_truncate(display_path(cwd), _CWD_MAX_CELLS)
    prefix, name = split_path(text)
    if not prefix:
        return [("seg.project", text)]
    fragments: list[StyleAndText] = [("seg.cwd", prefix)]
    if name:
        fragments.append(("seg.project", name))
    return fragments


def _mode_fragments(info: StatusInfoView) -> list[StyleAndText]:
    """Build the leading mode label for the prompt status panel."""
    mode = permission_mode_view(info.permission_mode)
    return [(mode.status_token, mode.label)]


def _context_fragments(context: ContextView | None) -> list[StyleAndText]:
    """Build the compact ``used (percent)`` context readout when a budget is present."""
    if context is None:
        return []
    if context.usage_ratio >= 0.9:
        token = "ctx.critical"
    elif context.should_compact or context.usage_ratio >= 0.7:
        token = "ctx.hot"
    else:
        token = "seg.ctx"
    used = _format_token_count(context.estimated_tokens)
    return [(token, f" {used} ({context.usage_ratio:.0%})")]


def _model_fragments(info: StatusInfoView) -> list[StyleAndText]:
    """Build ``model provider`` fragments for the prompt status panel."""
    fragments: list[StyleAndText] = [("seg.model", info.model)]
    if info.provider:
        fragments.append(("seg.sep", " "))
        fragments.append(("seg.provider", info.provider))
    return fragments


def _align_segments(
    left: list[StyleAndText],
    right: list[StyleAndText],
    width: int,
) -> list[StyleAndText]:
    """Join ``left`` and ``right`` fragment lists, right-aligning ``right`` within ``width``."""
    if not left and not right:
        return []
    if not left:
        return clip_fragments(right, width) if width > 0 else right
    if not right:
        return clip_fragments(left, width) if width > 0 else left
    if width <= 0:
        return [*left, ("seg.gap", "  "), *right]

    left_width = visible_width(left)
    right_width = visible_width(right)
    if left_width >= width:
        return clip_fragments(left, width)

    gap = width - left_width - right_width
    if gap >= 1:
        return [*left, ("seg.gap", " " * gap), *right]

    room = width - left_width - 1
    if room <= 0:
        return left
    return [*left, ("seg.gap", " "), *clip_fragments(right, room)]


def status_info_fragments(info: StatusInfoView) -> list[StyleAndText]:
    """Build fragments for the prompt status panel (mode, model, provider)."""
    fragments = _mode_fragments(info)
    fragments.append(("seg.sep", " · "))
    fragments.extend(_model_fragments(info))
    return fragments


def bottom_toolbar(
    view: StatusView,
    *,
    width: int = 0,
) -> list[StyleAndText]:
    """Build styled text fragments for the bottom status line (cwd, branch, context)."""
    left: list[StyleAndText] = []
    if view.cwd is not None:
        left.extend(_cwd_fragments(view.cwd))
    if view.git.branch:
        left.append(("seg.sep", ":"))
        left.append(("seg.branch", view.git.branch))
        if view.git.dirty:
            left.append(("seg.branch.dirty", "*"))
    return _align_segments(left, _context_fragments(view.context), width)


def _render_fragments(fragments: list[StyleAndText]) -> Text:
    text = Text()
    for token, piece in fragments:
        text.append(piece, style=_STATUS_COLORS.get(token, _STATUS_FG))
    return text


def render_status_info(info: StatusInfoView) -> Text:
    """Render the prompt status panel line (mode · model provider)."""
    return _render_fragments(status_info_fragments(info))


def render_status(view: StatusView, *, width: int = 0) -> Text:
    """Render the bottom status line into a Rich ``Text`` object."""
    return _render_fragments(bottom_toolbar(view, width=width))
