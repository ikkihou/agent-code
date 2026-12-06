"""Recurring cron job scheduler persisted to ``.agent/cron.json``."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from pathlib import Path


class CronJob:
    """Single recurring prompt or slash command scheduled at a fixed interval."""

    def __init__(
        self,
        job_id: str,
        slash: str,
        every_seconds: int,
        label: str = "",
        last_run_at: str | None = None,
        created_at: str | None = None,
    ) -> None:
        self.id = job_id
        self.slash = slash
        self.every_seconds = every_seconds
        self.label = label
        self.last_run_at = last_run_at
        self.created_at = created_at


def _cron_path(cwd: Path) -> Path:
    """Return ``<cwd>/.agent/cron.json``, creating ``.agent/`` if missing."""
    agent_dir = cwd / ".agent"
    agent_dir.mkdir(parents=True, exist_ok=True)
    return agent_dir / "cron.json"


def _load_jobs(cwd: Path) -> list[CronJob]:
    """Load persisted CronJobs from ``.agent/cron.json`` (returns ``[]`` if missing or invalid)."""
    fpath = _cron_path(cwd)
    if not fpath.exists():
        return []
    try:
        data = json.loads(fpath.read_text(encoding="utf-8"))
    except json.JSONDecodeError, OSError:
        return []

    jobs: list[CronJob] = []
    for item in data.get("jobs", []):
        try:
            job = CronJob(
                job_id=item["id"],
                slash=item["slash"],
                every_seconds=int(item["every_seconds"]),
                label=item.get("label", ""),
                last_run_at=item.get("last_run_at"),
                created_at=item.get("created_at"),
            )
        except KeyError, TypeError, ValueError:
            continue
        # A non-positive interval would fire on every poll forever; reject it here so a
        # hand-edited or stale file cannot spin the REPL.
        if job.every_seconds > 0:
            jobs.append(job)
    return jobs


def _save_jobs(cwd: Path, jobs: list[CronJob]) -> None:
    """Write ``jobs`` to ``.agent/cron.json``."""
    fpath = _cron_path(cwd)
    data = {
        "jobs": [
            {
                "id": j.id,
                "slash": j.slash,
                "every_seconds": j.every_seconds,
                "label": j.label,
                "last_run_at": j.last_run_at,
                "created_at": j.created_at,
            }
            for j in jobs
        ]
    }
    fpath.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _parse_iso_timestamp(iso_str: str | None) -> float:
    """Parse an ISO-8601 timestamp string into epoch seconds (0.0 if missing or invalid)."""
    if not iso_str:
        return 0.0
    try:
        dt = datetime.fromisoformat(iso_str)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0


class CronScheduler:
    """Interval scheduler polled by the frontend; it owns no thread of its own.

    ``poll_due()`` is meant to be called once a second from the event loop (the Textual
    app drives it with ``set_interval``). The one-shot CLI drains it explicitly.
    """

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self._jobs: list[CronJob] = _load_jobs(cwd)

    def add_job(self, slash: str, every_seconds: int, label: str = "") -> CronJob:
        """Create, persist, and return a new CronJob."""
        job = CronJob(
            job_id=uuid.uuid4().hex[:12],
            slash=slash,
            every_seconds=every_seconds,
            label=label,
        )
        self._jobs.append(job)
        _save_jobs(self.cwd, self._jobs)
        return job

    def list_jobs(self) -> list[CronJob]:
        """Return a snapshot of all active CronJobs."""
        return list(self._jobs)

    def cancel_job(self, job_id: str) -> bool:
        """Remove a job by ID and persist the updated list; return True if found."""
        for index, job in enumerate(self._jobs):
            if job.id == job_id:
                self._jobs.pop(index)
                _save_jobs(self.cwd, self._jobs)
                return True
        return False

    def poll_due(self) -> list[str]:
        """Return the prompts of all jobs that are due and update their timestamps."""
        now = datetime.now(timezone.utc)
        due: list[str] = []
        dirty = False
        for job in self._jobs:
            last_ts = _parse_iso_timestamp(job.last_run_at or job.created_at)
            if now.timestamp() - last_ts > job.every_seconds:
                due.append(job.slash)
                job.last_run_at = now.isoformat()
                dirty = True
        if dirty:
            _save_jobs(self.cwd, self._jobs)
        return due
