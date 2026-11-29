"""Tool handlers for creating, listing, and cancelling cron jobs."""

from __future__ import annotations

from typing import Any

from .scheduler import CronScheduler
from .tools import ToolContext


def _get_scheduler(ctx: ToolContext) -> CronScheduler:
    """Return the active REPL scheduler from runtime state, or a disk-backed instance."""
    if ctx.state is not None and ctx.state.scheduler is not None:
        return ctx.state.scheduler
    return CronScheduler(ctx.cwd)


def cron_create(args: dict[str, Any], ctx: ToolContext) -> str:
    """Create a recurring cron job from tool arguments."""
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


def cron_list(args: dict[str, Any], ctx: ToolContext) -> str:
    """Format all scheduled cron jobs as a human-readable list."""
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


def cron_cancel(args: dict[str, Any], ctx: ToolContext) -> str:
    """Cancel a scheduled cron job by ID."""
    scheduler = _get_scheduler(ctx)
    job_id = args.get("id", "")
    if not job_id:
        return "error: missing required argument 'id'"
    if scheduler.cancel_job(job_id):
        return f"Cron job cancelled: {job_id}"
    return f"error: job not found: {job_id}"
