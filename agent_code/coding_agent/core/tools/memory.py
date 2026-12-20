"""Cross-session memory tools: memory_write, memory_recall."""

from __future__ import annotations

from typing import Any

from ..memory import MEMORY_TYPES, recall_memory, write_memory
from .context import ToolContext
from .tool import Tool


async def _memory_write(args: dict[str, Any], ctx: ToolContext) -> str:
    """Persist a categorized memory entry under ``.agent/memory/``."""
    mem_type = args.get("type", "")
    title = args.get("title", "")
    body = args.get("body", "")
    if mem_type not in MEMORY_TYPES:
        return "error: type must be one of: user, feedback, project, reference"
    if not title:
        return "error: missing required argument 'title'"
    if not body:
        return "error: missing required argument 'body'"
    try:
        entry = write_memory(ctx.cwd, mem_type, title, body)
        return f"Memory saved: [{entry.mem_type}] {entry.title} -> {entry.file_path}"
    except Exception as exc:
        return f"error: {exc}"


async def _memory_recall(args: dict[str, Any], ctx: ToolContext) -> str:
    """Search cross-session memories by keywords and format matching snippets."""
    query = args.get("query", "")
    top_k = int(args.get("top_k", 5))
    if not query:
        return "error: missing required argument 'query'"
    try:
        entries = recall_memory(ctx.cwd, query, top_k=top_k)
        if not entries:
            return "(no matching memories found)"
        lines: list[str] = []
        for entry in entries:
            snippet = entry.body[:200] + ("..." if len(entry.body) > 200 else "")
            lines.extend(
                [
                    f"## [{entry.mem_type}] {entry.title}",
                    f"  file: {entry.file_path}",
                    f"  {snippet}",
                    "",
                ]
            )
        return "\n".join(lines)
    except Exception as exc:
        return f"error: {exc}"


def tools() -> list[Tool]:
    """Return memory Tool definitions."""
    return [
        Tool(
            name="memory_write",
            description=(
                "Write a fact to long-term memory. Memories persist across sessions. "
                "Use for: user preferences, project conventions, feedback received, "
                "technical references to external systems."
            ),
            run=_memory_write,
            low_risk_write=True,
            parameters={
                "type": "object",
                "properties": {
                    "type": {
                        "type": "string",
                        "enum": list(MEMORY_TYPES),
                        "description": "Memory category.",
                    },
                    "title": {
                        "type": "string",
                        "description": "Short title for this memory.",
                    },
                    "body": {
                        "type": "string",
                        "description": "Full markdown content of the memory.",
                    },
                },
                "required": ["type", "title", "body"],
            },
        ),
        Tool(
            name="memory_recall",
            description=(
                "Search long-term memory by keywords. Returns matching entries with snippets. "
                "Use when you need to recall facts about the user, project, or past decisions."
            ),
            run=_memory_recall,
            is_read_only=True,
            parameters={
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Keywords to search for.",
                    },
                    "top_k": {
                        "type": "integer",
                        "description": "Max results to return (default 5).",
                        "default": 5,
                    },
                },
                "required": ["query"],
            },
        ),
    ]
