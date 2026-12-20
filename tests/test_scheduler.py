"""CronScheduler unit tests: due-job polling and interval enforcement."""

from __future__ import annotations

import json
from pathlib import Path

from agent_code.coding_agent import CronScheduler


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


def test_zero_interval_job_from_disk_never_fires(tmp_path: Path) -> None:
    """A persisted job with a non-positive interval must be dropped, not fire every poll."""
    agent_dir = tmp_path / ".agent"
    agent_dir.mkdir()
    (agent_dir / "cron.json").write_text(
        json.dumps(
            {
                "jobs": [
                    {"id": "zero", "slash": "/help", "every_seconds": 0},
                    {"id": "neg", "slash": "/help", "every_seconds": -5},
                    {"id": "ok", "slash": "keep", "every_seconds": 3600},
                ]
            }
        ),
        encoding="utf-8",
    )

    sched = CronScheduler(tmp_path)

    assert [job.id for job in sched.list_jobs()] == ["ok"]
    assert sched.poll_due() == ["keep"]
