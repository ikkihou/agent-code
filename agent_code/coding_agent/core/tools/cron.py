"""Recurring cron job tools: cron_create, cron_list, cron_cancel."""

from __future__ import annotations

from typing import Any

from ..scheduler import CronScheduler
from .context import ToolContext
from .tool import Tool


def _get_scheduler(ctx: ToolContext) -> CronScheduler:
    """Return the active REPL scheduler from runtime state, or a disk-backed instance."""
    if ctx.state is not None and ctx.state.scheduler is not None:
        return ctx.state.scheduler
    return CronScheduler(ctx.cwd)


def create_job(args: dict[str, Any], ctx: ToolContext) -> str:
    """Create a recurring cron job from arguments (synchronous)."""
    scheduler = _get_scheduler(ctx)
    slash = args.get("slash", "")
    every_seconds = int(args.get("every_seconds", 0))
    label = args.get("label", "")
    if not slash:
        return "error: missing required argument 'slash'"
    if every_seconds <= 0:
        return "error: every_seconds must be positive"
    job = scheduler.add_job(slash, every_seconds, label)
    return f"Cron job created: {job.id} — every {every_seconds}s: {slash}"


def list_job_lines(ctx: ToolContext) -> str:
    """Format all scheduled cron jobs as a human-readable list (synchronous)."""
    scheduler = _get_scheduler(ctx)
    jobs = scheduler.list_jobs()
    if not jobs:
        return "(no cron jobs)"
    lines: list[str] = []
    for job in jobs:
        last = job.last_run_at or "never"
        label = f" — {job.label}" if job.label else ""
        lines.append(f"  [{job.id}] every {job.every_seconds}s: {job.slash}{label}  (last: {last})")
    return "\n".join(lines)


def cancel_job(args: dict[str, Any], ctx: ToolContext) -> str:
    """Cancel a scheduled cron job by ID (synchronous)."""
    scheduler = _get_scheduler(ctx)
    job_id = args.get("id", "")
    if not job_id:
        return "error: missing required argument 'id'"
    if scheduler.cancel_job(job_id):
        return f"Cron job cancelled: {job_id}"
    return f"error: job not found: {job_id}"


async def cron_create(args: dict[str, Any], ctx: ToolContext) -> str:
    """Create a recurring cron job from tool arguments."""
    return create_job(args, ctx)


async def cron_list(args: dict[str, Any], ctx: ToolContext) -> str:
    """Format all scheduled cron jobs as a human-readable list."""
    return list_job_lines(ctx)


async def cron_cancel(args: dict[str, Any], ctx: ToolContext) -> str:
    """Cancel a scheduled cron job by ID."""
    return cancel_job(args, ctx)


def tools() -> list[Tool]:
    """Return cron job Tool definitions."""
    return [
        Tool(
            name="cron_create",
            description=(
                "Create a recurring cron job. The job will re-run the given slash/prompt "
                "every N seconds. Use for periodic checks like PR status polling."
            ),
            run=cron_create,
            low_risk_write=True,
            parameters={
                "type": "object",
                "properties": {
                    "slash": {
                        "type": "string",
                        "description": "Slash command or prompt to run.",
                    },
                    "every_seconds": {
                        "type": "integer",
                        "description": "Interval in seconds.",
                    },
                    "label": {
                        "type": "string",
                        "description": "Optional human-readable label.",
                    },
                },
                "required": ["slash", "every_seconds"],
            },
        ),
        Tool(
            name="cron_list",
            description="List all active cron jobs with their IDs, intervals, and last-run times.",
            run=cron_list,
            is_read_only=True,
            parameters={"type": "object", "properties": {}, "required": []},
        ),
        Tool(
            name="cron_cancel",
            description="Cancel a cron job by its ID.",
            run=cron_cancel,
            low_risk_write=True,
            parameters={
                "type": "object",
                "properties": {
                    "id": {"type": "string", "description": "Cron job ID to cancel."},
                },
                "required": ["id"],
            },
        ),
    ]
