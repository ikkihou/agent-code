"""Pre-edit file backups and restoration under ``.agent/history/``."""

from __future__ import annotations

import shutil
import threading
from datetime import datetime, timezone
from pathlib import Path

_HISTORY_LOCK = threading.RLock()


def _history_dir(cwd: Path, rel_path: Path) -> Path:
    """Return the backup directory for a relative file path."""
    return cwd / ".agent" / "history" / rel_path


def backup(cwd: Path, path: Path, old_content: str) -> Path | None:
    """Write ``old_content`` to a timestamped backup under ``.agent/history/<rel_path>/``."""
    try:
        rel = path.resolve().relative_to(cwd.resolve())
    except ValueError:
        return None

    with _HISTORY_LOCK:
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%f")[:-3] + "Z"
        backup_dir = _history_dir(cwd, rel)
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup_path = backup_dir / timestamp
        counter = 1
        while backup_path.exists():
            backup_path = backup_dir / f"{timestamp}-{counter}"
            counter += 1

        try:
            backup_path.write_text(old_content, encoding="utf-8")
        except OSError:
            return None
        return backup_path


def latest_backup(cwd: Path, rel_path: Path) -> Path | None:
    """Return the most recent backup file for ``rel_path``, or None if none exists."""
    with _HISTORY_LOCK:
        backup_dir = _history_dir(cwd, rel_path)
        if not backup_dir.is_dir():
            return None
        backups = [p for p in backup_dir.iterdir() if p.is_file()]
        if not backups:
            return None
        return max(backups, key=lambda p: p.name)


def restore(cwd: Path, rel_path: Path) -> Path | None:
    """Overwrite ``rel_path`` with its latest backup and return the backup path."""
    with _HISTORY_LOCK:
        backup_path = latest_backup(cwd, rel_path)
        if backup_path is None:
            return None

        target = (cwd / rel_path).resolve()
        try:
            target.relative_to(cwd.resolve())
        except ValueError:
            return None

        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(backup_path, target)
        return backup_path
