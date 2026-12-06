"""Core tool types: Tool, ToolContext, and ToolRegistry."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ..fs_safety import ReadFileState, SkipPolicy
from ..model import ToolCall, ToolResult
from ..runtime import RuntimeState


@dataclass
class ToolContext:
    """Execution context passed to every tool invocation."""

    cwd: Path
    skip_policy: SkipPolicy = field(default_factory=SkipPolicy.default)
    read_state: ReadFileState = field(default_factory=ReadFileState)
    state: RuntimeState | None = None


ToolFunc = Callable[[dict[str, Any], ToolContext], Awaitable[str]]


@dataclass
class Tool:
    """Metadata and callable handler for a single model-accessible tool."""

    name: str
    description: str
    run: ToolFunc
    parameters: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "required": [],
        }
    )
    is_read_only: bool = False


ToolList = list[Tool]


class ToolRegistry:
    """Maps tool names to Tool definitions and dispatches tool calls."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool by its name."""
        self._tools[tool.name] = tool

    def list(self) -> ToolList:
        """Return all registered tools in registration order."""
        return list(self._tools.values())

    def get(self, name: str) -> Tool | None:
        """Look up a tool by name, or return None if unregistered."""
        return self._tools.get(name)

    async def run(self, call: ToolCall, context: ToolContext) -> ToolResult:
        """Execute ``call`` and return a ToolResult (returns an error result if unknown)."""
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                tool_call_id=call.id,
                content=f"unknown tool: {call.name}",
                is_error=True,
            )
        return ToolResult(
            tool_call_id=call.id, content=await tool.run(call.arguments, context)
        )
