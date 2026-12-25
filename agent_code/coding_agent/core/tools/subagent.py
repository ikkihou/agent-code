"""Subagent delegation tool: launch an isolated subagent and return its final report."""

from __future__ import annotations

from typing import Any

from agent_code.llm import ToolResult

from ..filesystem import truncate_output
from ..subagent_defs import SubagentRequest, SubagentResult
from .context import ToolContext
from .tool import Tool

SUBAGENT_RESULT_MAX_CHARS = 16000


def _default_description(prompt: str) -> str:
    """Build a short display description from the prompt's first non-empty line."""
    first_line = next((line.strip() for line in prompt.splitlines() if line.strip()), "")
    if len(first_line) > 60:
        return first_line[:57] + "..."
    return first_line or "subagent task"


async def _subagent(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    """Run a subagent task through the configured runner and return its final text."""
    prompt = str(args.get("prompt", "")).strip()
    if not prompt:
        return ToolResult(content="error: missing required argument 'prompt'", is_error=True)
    runner = ctx.subagent_runner
    if runner is None:
        return ToolResult(
            content="error: subagent execution is not available in this context",
            is_error=True,
        )

    description = str(args.get("description", "")).strip() or _default_description(prompt)
    subagent_type = str(args.get("subagent_type", "")).strip() or "general-purpose"
    request = SubagentRequest(
        description=description,
        prompt=prompt,
        subagent_type=subagent_type,
    )

    result: SubagentResult = await runner(request, ctx)
    content = truncate_output(result.content, max_chars=SUBAGENT_RESULT_MAX_CHARS)
    if result.is_error and not content.startswith("error:"):
        content = f"error: {content}"
    return ToolResult(
        content=content,
        is_error=result.is_error,
        details={
            "subagent_type": result.agent_type or subagent_type,
            "steps": result.steps,
            "tool_calls": result.tool_calls,
        },
    )


def tools() -> list[Tool]:
    """Return the subagent delegation Tool definition."""
    return [
        Tool(
            name="subagent",
            description=(
                "Delegate a focused task to an isolated subagent with its own conversation "
                "context. The subagent works with a restricted tool set and returns its final "
                "report; only that report is added to the parent conversation. Built-in types: "
                "general-purpose (all tools), explore (read-only search), plan (read-only "
                "planning); custom types come from .agent/agents/*.md or "
                ".claude/agents/*.md. Subagents cannot launch further subagents."
            ),
            run=_subagent,
            plan_allowed=True,
            low_risk_write=True,
            parameters={
                "type": "object",
                "properties": {
                    "description": {
                        "type": "string",
                        "description": "Short 3-5 word description of the delegated task.",
                    },
                    "prompt": {
                        "type": "string",
                        "description": "Complete task instructions for the subagent.",
                    },
                    "subagent_type": {
                        "type": "string",
                        "description": (
                            "Type of subagent to launch (default: general-purpose). "
                            "See the available-subagents section of the system prompt."
                        ),
                    },
                },
                "required": ["prompt"],
            },
        ),
    ]
