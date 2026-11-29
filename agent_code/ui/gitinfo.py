"""Timeout-bounded Git status probe for the status bar."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass
from pathlib import Path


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
