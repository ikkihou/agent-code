"""Background shell process launcher writing output to ``.bg/<id>.out|.err``."""

from __future__ import annotations

import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any

from .bash_runner import MINIMAL_ENV


def start_background(command: str, cwd: Path) -> dict[str, Any]:
    """Spawn ``command`` in the background and stream stdout/stderr to ``.bg/`` files."""
    bg_id = f"bg-{uuid.uuid4().hex[:8]}"
    bg_dir = cwd / ".bg"
    bg_dir.mkdir(parents=True, exist_ok=True)
    out_path = bg_dir / f"{bg_id}.out"
    err_path = bg_dir / f"{bg_id}.err"

    out_f = open(out_path, "w", encoding="utf-8", errors="replace")
    err_f = open(err_path, "w", encoding="utf-8", errors="replace")

    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(cwd),
        env=MINIMAL_ENV,
        stdin=subprocess.DEVNULL,
        stdout=out_f,
        stderr=err_f,
    )

    def wait_and_close() -> None:
        proc.wait()
        out_f.close()
        err_f.close()

    threading.Thread(target=wait_and_close, daemon=True).start()

    return {
        "background_id": bg_id,
        "output_file": str(out_path.relative_to(cwd)),
        "stderr_file": str(err_path.relative_to(cwd)),
        "pid": proc.pid,
        "message": (
            f"Started in background with ID: {bg_id}. "
            f"Output: .bg/{bg_id}.out, Stderr: .bg/{bg_id}.err. "
            f'Use bash("cat .bg/{bg_id}.out") to check output, '
            f'bash("kill {proc.pid}") to stop.'
        ),
    }
