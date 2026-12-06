"""CronScheduler unit tests: due-job polling and interval enforcement."""

from __future__ import annotations

from pathlib import Path

from agent_code.scheduler import CronScheduler


def test_poll_due_returns_fireable_job_once(tmp_path: Path) -> None:
    sched = CronScheduler(tmp_path)
    sched.add_job("/loop list", every_seconds=1)

    assert sched.poll_due() == ["/loop list"]
    assert sched.poll_due() == []


def test_poll_due_respects_interval(tmp_path: Path) -> None:
    sched = CronScheduler(tmp_path)
    sched.add_job("prompt", every_seconds=3600)

    assert sched.poll_due() == ["prompt"]
    assert sched.poll_due() == []


def test_poll_due_returns_multiple_due_jobs(tmp_path: Path) -> None:
    sched = CronScheduler(tmp_path)
    sched.add_job("prompt A", every_seconds=1)
    sched.add_job("prompt B", every_seconds=1)

    assert sched.poll_due() == ["prompt A", "prompt B"]
    assert sched.poll_due() == []
