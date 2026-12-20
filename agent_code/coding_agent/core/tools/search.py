"""File pattern and content search tools: glob, grep."""

from __future__ import annotations

import asyncio
import re
import shutil
from pathlib import Path
from typing import Any

from ..filesystem import (
    ensure_text_file,
    read_text_file,
    resolve_in_cwd,
    should_skip,
    truncate_output,
)
from ..shell import decode_subprocess_output
from .context import ToolContext
from .tool import Tool


async def glob(args: dict[str, Any], ctx: ToolContext) -> str:
    """Find files matching ``pattern`` under cwd, sorted by modification time (newest first)."""
    pattern = args.get("pattern", "")
    if not pattern:
        return "error: missing required argument 'pattern'"

    matches: list[tuple[Path, float]] = []
    try:
        for path in ctx.cwd.rglob(pattern):
            rel = path.relative_to(ctx.cwd)
            if should_skip(rel, ctx.skip_policy):
                continue
            try:
                mtime = path.stat().st_mtime
            except OSError:
                continue  # path vanished while walking
            matches.append((path, mtime))
    except NotImplementedError as exc:
        return f"error: {exc}"

    matches.sort(key=lambda item: item[1], reverse=True)
    lines = [str(p.relative_to(ctx.cwd)) for p, _ in matches[:200]]
    return truncate_output("\n".join(lines) or "(no matches)")


async def grep(args: dict[str, Any], ctx: ToolContext) -> str:
    """Search file contents by regular expression using ripgrep or a Python fallback."""
    pattern = args.get("pattern", "")
    if not pattern:
        return "error: missing required argument 'pattern'"
    path_arg = args.get("path", ".")
    glob_arg = args.get("glob")
    ignore_case = bool(args.get("ignore_case", False))

    try:
        base = resolve_in_cwd(ctx.cwd, path_arg)
    except ValueError as exc:
        return f"error: {exc}"

    if shutil.which("rg"):
        return await _grep_ripgrep(pattern, base, glob_arg, ignore_case, ctx)
    return await asyncio.to_thread(
        _grep_python, pattern, base, glob_arg, ignore_case, ctx
    )


async def _grep_ripgrep(
    pattern: str,
    base: Path,
    glob_arg: str | None,
    ignore_case: bool,
    ctx: ToolContext,
) -> str:
    """Run ``rg`` and relativize matched file paths to ``ctx.cwd``."""
    cmd: list[str] = ["rg", "--line-number", "--no-heading", "--max-columns", "500"]
    if ignore_case:
        cmd.append("-i")
    for name in ctx.skip_policy.skip_dirs:
        cmd.extend(["--glob", f"!{name}/**"])
    if glob_arg:
        cmd.extend(["--glob", glob_arg])
    cmd.extend([pattern, str(base)])
    try:
        proc = await asyncio.create_subprocess_exec(
            *cmd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=30)
    except (asyncio.TimeoutError, OSError) as exc:
        return f"error: {exc}"

    if proc.returncode not in (0, 1):
        stderr_text = decode_subprocess_output(stderr_b)
        return f"error: rg: {stderr_text.strip() or proc.returncode}"
    stdout = decode_subprocess_output(stdout_b)
    return truncate_output(_relativize_rg_output(stdout, ctx.cwd) or "(no matches)")


def _relativize_rg_output(stdout: str, cwd: Path) -> str:
    """Strip the ``<cwd>/`` prefix from ripgrep output lines."""
    cwd_prefixes = (f"{cwd}/", f"{cwd}\\")
    lines = []
    for line in stdout.splitlines():
        for prefix in cwd_prefixes:
            if line.startswith(prefix):
                line = line[len(prefix) :]
                break
        lines.append(line)
    return "\n".join(lines).strip()


def _grep_python(
    pattern: str,
    base: Path,
    glob_arg: str | None,
    ignore_case: bool,
    ctx: ToolContext,
) -> str:
    """Pure-Python regex search fallback when ``rg`` is not installed."""
    flags = re.IGNORECASE if ignore_case else 0
    try:
        regex = re.compile(pattern, flags)
    except re.error as exc:
        return f"error: invalid regex: {exc}"

    if base.is_file():
        candidates: list[Path] = [base]
    else:
        candidates = []
        try:
            for path in base.rglob(glob_arg or "*"):
                if not path.is_file():
                    continue
                rel = path.relative_to(ctx.cwd)
                if not should_skip(rel, ctx.skip_policy):
                    candidates.append(path)
        except NotImplementedError as exc:
            return f"error: {exc}"

    hits: list[str] = []
    for path in candidates:
        try:
            ensure_text_file(path)
            text, _ = read_text_file(path)
        except ValueError, OSError:
            continue
        rel = path.relative_to(ctx.cwd)
        for lineno, line in enumerate(text.splitlines(), start=1):
            if regex.search(line):
                hits.append(f"{rel}:{lineno}:{line}")
    return truncate_output("\n".join(hits) or "(no matches)")


def tools() -> list[Tool]:
    """Return file and content search Tool definitions."""
    return [
        Tool(
            name="glob",
            description="Find files by glob pattern, e.g. '**/*.py'.",
            run=glob,
            is_read_only=True,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string"},
                    "path": {"type": "string"},
                    "ignore_case": {"type": "boolean"},
                },
                "required": ["pattern"],
            },
        ),
        Tool(
            name="grep",
            description="Search file contents with a regular expression (ripgrep if available).",
            run=grep,
            is_read_only=True,
            parameters={
                "type": "object",
                "properties": {
                    "pattern": {"type": "string", "description": "Regular expression."},
                    "path": {
                        "type": "string",
                        "description": "Relative path; defaults to '.'.",
                        "default": ".",
                    },
                    "glob": {
                        "type": "string",
                        "description": "Optional file glob filter, e.g. '*.py'.",
                    },
                    "ignore_case": {
                        "type": "boolean",
                        "description": "Case-insensitive match.",
                        "default": False,
                    },
                },
                "required": ["pattern"],
            },
        ),
    ]
