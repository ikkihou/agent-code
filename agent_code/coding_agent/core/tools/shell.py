"""Shell tool: bash."""

from __future__ import annotations

from typing import Any

from ..permissions import check_bash_permission
from ..shell import run_sync, start_background
from .context import ToolContext
from .tool import Tool


async def bash(args: dict[str, Any], ctx: ToolContext) -> str:
    """Execute a shell command synchronously or in the background."""
    command = args.get("command", "")
    if not command:
        return "error: missing required argument 'command'"
    timeout = int(args.get("timeout", 30))
    background = bool(args.get("background", False))

    if background:
        result = await start_background(command, ctx.cwd)
        return (
            f"Command running in background with ID: {result['background_id']}.\n"
            f"Output is being written to: {result['output_file']}\n"
            f"Stderr is being written to: {result['stderr_file']}\n"
            f"PID: {result['pid']}\n\n"
            f"{result['message']}"
        )

    signal = ctx.state.abort_event if ctx.state is not None else None
    return await run_sync(command, ctx.cwd, timeout=timeout, signal=signal)


def tools() -> list[Tool]:
    """Return the shell Tool definition."""
    return [
        Tool(
            name="bash",
            description=(
                "Execute a shell command. Working directory persists but shell state "
                "does not (each call is a fresh shell). timeout in seconds (default 30). "
                "Avoid cd; use the tool's implicit cwd instead."
            ),
            run=bash,
            permission_checker=check_bash_permission,
            parameters={
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "Shell command to execute.",
                    },
                    "timeout": {
                        "type": "integer",
                        "description": "Timeout in seconds, default 30.",
                        "default": 30,
                    },
                    "background": {
                        "type": "boolean",
                        "description": "Run in background. Returns immediately with a background_id. Default false.",
                        "default": False,
                    },
                },
                "required": ["command"],
            },
        ),
    ]
