"""Synchronous shell command execution in an isolated minimal environment."""

from __future__ import annotations

import os
import subprocess
from pathlib import Path

from .fs_safety import decode_subprocess_output, truncate_output

MINIMAL_ENV: dict[str, str] = {
    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    "HOME": os.environ.get("HOME", ""),
    "USER": os.environ.get("USER", ""),
    "SHELL": os.environ.get("SHELL", "/bin/bash"),
}

_BASH_OUTPUT_MAX_CHARS = 12000


def run_sync(command: str, cwd: Path, timeout: int = 30) -> str:
    """Run ``command`` synchronously in ``cwd`` with ``MINIMAL_ENV`` and return truncated output."""
    try:
        proc = subprocess.run(
            command,
            shell=True,
            cwd=str(cwd),
            env=MINIMAL_ENV,
            capture_output=True,
            timeout=timeout,
        )
    except subprocess.TimeoutExpired:
        return f"error: command timed out after {timeout}s"

    output = decode_subprocess_output(proc.stdout)
    if proc.stderr:
        stderr_text = decode_subprocess_output(proc.stderr)
        if stderr_text.strip():
            output += "\n[stderr]\n" + stderr_text

    truncated = truncate_output(output.strip(), max_chars=_BASH_OUTPUT_MAX_CHARS)
    if proc.returncode != 0:
        return f"exit code {proc.returncode}\n{truncated}"
    return truncated if truncated else "(no output)"
