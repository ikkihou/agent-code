"""Default tool registry aggregation across all domain tool modules."""

from __future__ import annotations

from agent_code.agent import ToolRegistry

from . import cron, edit, memory, plan, question, read, search, shell, subagent, todo, web
from .execution import apply_default_policy


def default_tools() -> ToolRegistry:
    """Assemble and return the default ToolRegistry containing all built-in tools."""
    registry = ToolRegistry()
    for tool in (
        *read.tools(),
        *search.tools(),
        *edit.tools(),
        *shell.tools(),
        *memory.tools(),
        *todo.tools(),
        *plan.tools(),
        *question.tools(),
        *web.tools(),
        *cron.tools(),
        *subagent.tools(),
    ):
        registry.register(apply_default_policy(tool))
    return registry
