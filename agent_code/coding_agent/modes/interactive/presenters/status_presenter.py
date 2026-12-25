"""Status presenter: builds immutable status views and probes Git off the UI thread."""

from __future__ import annotations

import asyncio
import subprocess
import time
from collections.abc import Callable
from pathlib import Path

from agent_code.coding_agent import RuntimeState

from ..chrome.panels import StatusBar, StatusInfo
from ..chrome.status import ContextView, GitInfo, StatusInfoView, StatusView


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


class StatusPresenter:
    """Produces status snapshots for widgets and refreshes cached Git info asynchronously."""

    def __init__(
        self,
        state: RuntimeState,
        cwd: Path | None = None,
        *,
        git_ttl: float = 2.0,
        git_probe: Callable[[Path | None], GitInfo] = read_git,
    ) -> None:
        self.GIT_TTL = git_ttl
        self._state = state
        self._cwd = cwd
        self._git_probe = git_probe
        self._git = GitInfo()
        self._git_at = float("-inf")
        self._git_pending = False
        self._git_task: asyncio.Task[None] | None = None
        self._info_widget: StatusInfo | None = None
        self._bar_widget: StatusBar | None = None

    def attach(self, info: StatusInfo, bar: StatusBar) -> None:
        """Bind status widgets and render their initial snapshot."""
        self._info_widget = info
        self._bar_widget = bar
        bar.set_provider(self.view_for_width)
        self.refresh()

    def info_view(self) -> StatusInfoView:
        """Build the immutable mode/model/provider view."""
        state = self._state
        return StatusInfoView(
            permission_mode=state.permission_mode,
            model=state.model,
            provider=str(state.provider or ""),
        )

    def view(self, width: int = 0) -> StatusView:
        """Build the immutable bottom status view for ``width``."""
        context: ContextView | None = None
        budget = self._state.context_budget
        if budget is not None:
            snapshot = budget.snapshot()
            context = ContextView(
                estimated_tokens=snapshot.estimated_tokens,
                usage_ratio=snapshot.usage_ratio,
                should_compact=snapshot.should_compact,
            )
        return StatusView(
            info=self.info_view(),
            cwd=self._cwd,
            git=self._git,
            context=context,
        )

    def view_for_width(self, width: int) -> StatusView:
        """Return a bottom-status view, refreshing stale Git info in the background."""
        self._maybe_schedule_git_probe()
        return self.view(width)

    def refresh(self) -> None:
        """Push fresh snapshots to the status widgets, starting a Git probe when stale."""
        self._maybe_schedule_git_probe()
        if self._info_widget is not None:
            self._info_widget.show(self.info_view())
        if self._bar_widget is not None:
            self._bar_widget.show(self.view(self._bar_widget.content_size.width))

    def _maybe_schedule_git_probe(self) -> None:
        """Schedule a Git probe when the cached value exceeded its TTL."""
        if self._git_pending:
            return
        if time.monotonic() - self._git_at >= self.GIT_TTL:
            self._schedule_git_probe()

    def _schedule_git_probe(self) -> None:
        """Schedule one background Git probe if an event loop is running."""
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._git_pending = True
        self._git_task = loop.create_task(self._probe_git())

    async def _probe_git(self) -> None:
        """Run the blocking Git probe in a worker thread and then refresh widgets."""
        try:
            self._git = await asyncio.to_thread(self._git_probe, self._cwd)
        except Exception:
            self._git = GitInfo()
        finally:
            self._git_pending = False
            self._git_at = time.monotonic()
        self.refresh()

    def close(self) -> None:
        """Cancel any in-flight Git probe task."""
        if self._git_task is not None and not self._git_task.done():
            self._git_task.cancel()
        self._git_task = None
        self._git_pending = False
