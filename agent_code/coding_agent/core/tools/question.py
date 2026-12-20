"""User-interaction tool: ask_user_question."""

from __future__ import annotations

from typing import Any

from .context import ToolContext
from .tool import Tool


async def _ask_user_question(args: dict[str, Any], ctx: ToolContext) -> str:
    """Fallback handler for ``ask_user_question`` (normally intercepted by tool_execution)."""
    if not args.get("prompt", ""):
        return "error: missing required argument 'prompt'"
    options = args.get("options", [])
    if not options or not isinstance(options, list):
        return "error: options must be a non-empty list"
    return "error: ask_user_question must be handled by the harness, not executed directly"


def tools() -> list[Tool]:
    """Return user question Tool definitions."""
    return [
        Tool(
            name="ask_user_question",
            description=(
                "Ask the user a structured single-choice question. "
                "Use when you need to decide between multiple approaches "
                "or need user preference before proceeding."
            ),
            run=_ask_user_question,
            requires_ask=True,
            always_ask=True,
            parameters={
                "type": "object",
                "properties": {
                    "prompt": {
                        "type": "string",
                        "description": "The question to ask the user. Should end with ?.",
                    },
                    "options": {
                        "type": "array",
                        "description": "List of option labels (2-4 recommended).",
                        "items": {"type": "string"},
                    },
                },
                "required": ["prompt", "options"],
            },
        ),
    ]
