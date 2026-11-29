"""CronScheduler unit tests: pending queue draining and interval enforcement."""

from __future__ import annotations

from pathlib import Path

from agent_code.scheduler import CronScheduler


def test_drain_pending_returns_queued_prompts(tmp_path: Path) -> None:
    sched = CronScheduler(tmp_path)
    sched._pending.put("prompt A")
    sched._pending.put("prompt B")

    assert sched.drain_pending() == ["prompt A", "prompt B"]
    assert sched.drain_pending() == []


def test_enqueue_due_jobs_enqueues_fireable_job(tmp_path: Path) -> None:
    sched = CronScheduler(tmp_path)
    sched.add_job("/loop list", every_seconds=1)

    sched._enqueue_due_jobs()
    assert sched.drain_pending() == ["/loop list"]


def test_enqueue_due_jobs_respects_interval(tmp_path: Path) -> None:
    sched = CronScheduler(tmp_path)
    sched.add_job("prompt", every_seconds=3600)

    sched._enqueue_due_jobs()
    assert sched.drain_pending() == ["prompt"]

    sched._enqueue_due_jobs()
    assert sched.drain_pending() == []
