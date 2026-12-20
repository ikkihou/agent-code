"""Plan mode transition tools: enter_plan_mode, exit_plan_mode."""

from __future__ import annotations

from typing import Any

from .context import ToolContext
from .tool import Tool


async def enter_plan_mode(args: dict[str, Any], ctx: ToolContext) -> str:
    """Switch the active permission mode to ``plan`` (read-only until approval)."""
    state = ctx.state
    if state is None:
        return "error: no runtime state"

    state.set_permission_mode("plan")
    return (
        "Plan mode on. Draft a plan—write tools are denied. "
        "When the plan is ready, you MUST call exit_plan_mode(plan_summary). "
        "Do not ask for approval in final text."
    )


async def exit_plan_mode(args: dict[str, Any], ctx: ToolContext) -> str:
    """Confirm plan approval after the tool execution layer approves the plan summary."""
    return "Plan approved. Write tools are now enabled."


def tools() -> list[Tool]:
    """Return plan mode Tool definitions."""
    return [
        Tool(
            name="enter_plan_mode",
            description=(
                "Enter plan mode: draft a plan before writing. Write tools are denied until approval. "
                "When the plan is ready, call exit_plan_mode(plan_summary). Do not ask for approval in final text."
            ),
            run=enter_plan_mode,
            plan_allowed=True,
            low_risk_write=True,
            parameters={"type": "object", "properties": {}, "required": []},
        ),
        Tool(
            name="exit_plan_mode",
            description=(
                "Submit your plan for user approval. Use this when the plan is ready. "
                "Write tools unlock only after the user approves."
            ),
            run=exit_plan_mode,
            plan_allowed=True,
            low_risk_write=True,
            plan_boundary=True,
            parameters={
                "type": "object",
                "properties": {
                    "plan_summary": {
                        "type": "string",
                        "description": "The plan to review.",
                    }
                },
                "required": ["plan_summary"],
            },
        ),
    ]
