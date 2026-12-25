"""Coding-agent Tool definition layered over the generic engine tool protocol."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from agent_code.agent import Tool as BaseTool
from agent_code.llm import ToolResult


@dataclass
class Tool(BaseTool):
    """Tool definition carrying coding-agent permission, preflight, and confirmation policy."""

    plan_allowed: bool = False
    low_risk_write: bool = False
    requires_ask: bool = False
    always_ask: bool = False
    plan_boundary: bool = False
    permission_checker: Callable[[dict[str, Any], Path], Any] | None = None
    preflight: Callable[..., tuple[Any, str | None]] | None = None
    confirm: Callable[..., Awaitable[tuple[ToolResult | None, str]]] | None = None
    intercept: Callable[..., Awaitable[ToolResult | None]] | None = None
