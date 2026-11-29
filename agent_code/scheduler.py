"""Recurring cron job scheduler persisted to ``.agent/cron.json``."""

from __future__ import annotations

import json
import threading
import uuid
from datetime import datetime, timezone
from pathlib import Path
from queue import Empty, Queue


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
            jobs.append(
                CronJob(
                    job_id=item["id"],
                    slash=item["slash"],
                    every_seconds=item["every_seconds"],
                    label=item.get("label", ""),
                    last_run_at=item.get("last_run_at"),
                    created_at=item.get("created_at"),
                )
            )
        except KeyError, TypeError:
            continue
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
    """Background daemon that queues due job prompts for the REPL worker to drain."""

    def __init__(self, cwd: Path) -> None:
        self.cwd = cwd
        self._jobs: list[CronJob] = _load_jobs(cwd)
        self._pending: Queue[str] = Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._stop_event = threading.Event()
        self._lock = threading.Lock()

    def add_job(self, slash: str, every_seconds: int, label: str = "") -> CronJob:
        """Create, persist, and return a new CronJob."""
        job = CronJob(
            job_id=uuid.uuid4().hex[:12],
            slash=slash,
            every_seconds=every_seconds,
            label=label,
        )
        with self._lock:
            self._jobs.append(job)
            _save_jobs(self.cwd, self._jobs)
        return job

    def list_jobs(self) -> list[CronJob]:
        """Return a snapshot of all active CronJobs."""
        with self._lock:
            return list(self._jobs)

    def cancel_job(self, job_id: str) -> bool:
        """Remove a job by ID and persist the updated list; return True if found."""
        with self._lock:
            for index, job in enumerate(self._jobs):
                if job.id == job_id:
                    self._jobs.pop(index)
                    _save_jobs(self.cwd, self._jobs)
                    return True
        return False

    def drain_pending(self) -> list[str]:
        """Remove and return all due job prompts currently in the pending queue."""
        items: list[str] = []
        while not self._pending.empty():
            try:
                items.append(self._pending.get_nowait())
            except Empty:
                break
        return items

    def _enqueue_due_jobs(self) -> None:
        """Check all jobs against the current time, enqueue due prompts, and update timestamps."""
        now_ts = datetime.now(timezone.utc).timestamp()
        dirty = False
        with self._lock:
            for job in self._jobs:
                last_ts = _parse_iso_timestamp(job.last_run_at or job.created_at)
                if now_ts - last_ts > job.every_seconds:
                    self._pending.put(job.slash)
                    job.last_run_at = datetime.now(timezone.utc).isoformat()
                    dirty = True
            if dirty:
                _save_jobs(self.cwd, self._jobs)

    def _scheduler_loop(self) -> None:
        """Poll for due jobs every second until stopped."""
        while not self._stop_event.is_set():
            self._stop_event.wait(1.0)
            if self._stop_event.is_set():
                break
            self._enqueue_due_jobs()

    def start(self) -> None:
        """Start the background daemon thread if not already running."""
        if self._running:
            return
        self._running = True
        self._stop_event.clear()
        self._thread = threading.Thread(target=self._scheduler_loop, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        """Signal the background daemon thread to stop."""
        if not self._running:
            return
        self._running = False
        self._stop_event.set()
