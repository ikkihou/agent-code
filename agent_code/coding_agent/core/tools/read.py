"""File and directory reading tools: read_file, list_files."""

from __future__ import annotations

from typing import Any

from ..filesystem import (
    ensure_text_file,
    ensure_within_size,
    read_text_file,
    resolve_in_cwd,
    should_skip,
    truncate_output,
)
from .context import ToolContext
from .tool import Tool

RANGED_READ_MAX_BYTES = 20 * 1024 * 1024


def _read_ranged_lines(text: str, offset: Any, limit: Any) -> str:
    """Slice ``text`` using 1-indexed ``offset`` and ``limit``, returning numbered lines."""
    try:
        start_line = int(offset) if offset is not None else 1
        max_lines = int(limit) if limit is not None else None
    except TypeError, ValueError:
        return "error: offset/limit must be integers"
    if start_line < 1:
        return "error: offset must be >= 1 (1-indexed)"
    if max_lines is not None and max_lines < 1:
        return "error: limit must be >= 1"

    lines = text.splitlines()
    start = start_line - 1
    if start >= len(lines):
        return ""
    end = None if max_lines is None else start + max_lines
    numbered = [f"{start + 1 + i}\t{line}" for i, line in enumerate(lines[start:end])]
    return truncate_output("\n".join(numbered))


async def read_file(args: dict[str, Any], ctx: ToolContext) -> str:
    """Read a text file inside cwd, supporting optional 1-indexed ``offset`` and ``limit``."""
    path_str = args.get("path", "")
    if not path_str:
        return "error: missing required argument 'path'"
    offset = args.get("offset")
    limit = args.get("limit")
    use_range = offset is not None or limit is not None
    try:
        path = resolve_in_cwd(ctx.cwd, path_str)
        ensure_text_file(path)
        if use_range:
            size = path.stat().st_size
            if size > RANGED_READ_MAX_BYTES:
                return (
                    f"error: file too large for a ranged read: {size} bytes > "
                    f"{RANGED_READ_MAX_BYTES}; use grep or a smaller offset/limit"
                )
        else:
            ensure_within_size(path)
        text, _ = read_text_file(path)
    except (FileNotFoundError, IsADirectoryError, ValueError) as exc:
        return f"error: {exc}"

    ctx.read_state.record(path, text)
    if not use_range:
        return truncate_output(text)
    return _read_ranged_lines(text, offset, limit)


async def list_files(args: dict[str, Any], ctx: ToolContext) -> str:
    """List immediate directory entries under ``path`` (directories first)."""
    path_str = args.get("path", ".")
    try:
        base = resolve_in_cwd(ctx.cwd, path_str)
    except ValueError as exc:
        return f"error: {exc}"
    if not base.is_dir():
        return f"error: not a directory: {path_str}"
    entries: list[str] = []
    for child in sorted(base.iterdir(), key=lambda p: (not p.is_dir(), p.name)):
        rel = child.relative_to(ctx.cwd)
        if should_skip(rel, ctx.skip_policy):
            continue
        entries.append(f"{child.name}/" if child.is_dir() else child.name)
    return truncate_output("\n".join(entries) or "(empty)")


def tools() -> list[Tool]:
    """Return file and directory reading Tool definitions."""
    return [
        Tool(
            name="read_file",
            description="Read a text file under the current working directory. Argument 'path' is the file path relative to the working directory.",
            run=read_file,
            is_read_only=True,
            parameters={
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "offset": {
                        "type": "integer",
                        "description": "1-indexed start line for a ranged read.",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Maximum number of lines to return.",
                    },
                },
                "required": ["path"],
            },
        ),
        Tool(
            name="list_files",
            description="List files in a directory under the current working directory. Argument 'path' is the directory path relative to the working directory, default is current directory.",
            run=list_files,
            is_read_only=True,
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": [],
            },
        ),
    ]
