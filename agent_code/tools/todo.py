"""Session task list tools: todo_write, todo_read."""

from __future__ import annotations

from typing import Any

from ..runtime import TodoItem
from .core import Tool, ToolContext

_TODO_ICONS: dict[str, str] = {"pending": "○", "in_progress": "◉", "completed": "✓"}
_VERIFY_KEYWORDS: tuple[str, ...] = ("test", "pytest", "verify", "lint", "check")


def format_todo_list(items: list[TodoItem]) -> str:
    """Format a list of TodoItems with status glyphs."""
    return "\n".join(f"  {_TODO_ICONS.get(t.status, '?')} {t.content}" for t in items) or (
        "(no todos)"
    )


def todo_write(args: dict[str, Any], ctx: ToolContext) -> str:
    """Replace the session's todo list and remind the model if verification is missing."""
    state = ctx.state
    if state is None:
        return "error: no runtime state"
    items = [
        TodoItem(
            content=t.get("content", ""),
            status=t.get("status", "pending"),
            active_form=t.get("activeForm", ""),
        )
        for t in args.get("todos", [])
    ]
    state.todo_store = items

    lines = [format_todo_list(items), "", "Todos updated"]
    completed = sum(1 for t in items if t.status == "completed")
    has_verify = any(any(k in t.content.lower() for k in _VERIFY_KEYWORDS) for t in items)
    if completed >= 3 and not has_verify:
        lines.append(
            "Hint: 3+ tasks were closed without a verification step; add a test/verification "
            "item before wrapping up."
        )
    return "\n".join(lines)


def todo_read(args: dict[str, Any], ctx: ToolContext) -> str:
    """Return the formatted current todo list."""
    state = ctx.state
    return format_todo_list(state.todo_store) if state else "(no todos)"


def tools() -> list[Tool]:
    """Return todo Tool definitions."""
    return [
        Tool(
            name="todo_write",
            description=(
                "Create and manage a structured task list. Use for multi-step tasks (3+ steps). "
                "Keep exactly ONE item in_progress. Mark completed immediately when done. "
                "The todos array is a FULL replacement—always send the entire list."
            ),
            run=todo_write,
            parameters={
                "type": "object",
                "properties": {
                    "todos": {
                        "type": "array",
                        "items": {
                            "type": "object",
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "Imperative task name.",
                                },
                                "status": {
                                    "type": "string",
                                    "enum": ["pending", "in_progress", "completed"],
                                },
                                "activeForm": {
                                    "type": "string",
                                    "description": "Present-continuous form.",
                                },
                            },
                            "required": ["content", "status", "activeForm"],
                        },
                    },
                },
                "required": ["todos"],
            },
            is_read_only=False,
        ),
        Tool(
            name="todo_read",
            description="Read the current todo list.",
            run=todo_read,
            parameters={"type": "object", "properties": {}, "required": []},
            is_read_only=True,
        ),
    ]
