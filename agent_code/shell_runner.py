"""Synchronous and background shell command execution in an isolated minimal environment."""

from __future__ import annotations

import locale
import os
import signal as signal_mod
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .fs_safety import truncate_output
from .model import CancellationSignal

MINIMAL_ENV: dict[str, str] = {
    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
    "HOME": os.environ.get("HOME", ""),
    "USER": os.environ.get("USER", ""),
    "SHELL": os.environ.get("SHELL", "/bin/bash"),
}

_BASH_OUTPUT_MAX_CHARS = 12000
_POLL_INTERVAL_S = 0.05


@dataclass(frozen=True)
class SubprocessOutcome:
    """Result of running a synchronous subprocess with timeout and abort polling."""

    returncode: int
    stdout: bytes
    stderr: bytes
    timed_out: bool = False
    aborted: bool = False


def decode_subprocess_output(data: bytes | None, *, encodings: list[str] | None = None) -> str:
    """Decode subprocess bytes trying UTF-8 first, then system locale encoding."""
    if not data:
        return ""
    candidates = encodings or ["utf-8", locale.getpreferredencoding(False)]
    for encoding in dict.fromkeys(candidates):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="replace")


def _kill_process_tree(proc: subprocess.Popen[bytes]) -> None:
    """Terminate ``proc`` and any child processes it spawned."""
    if proc.poll() is not None:
        return
    if os.name == "nt":
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True,
                timeout=2,
                check=False,
            )
        except OSError, subprocess.SubprocessError:
            pass
    else:
        killpg = getattr(os, "killpg", None)
        if killpg is not None:
            try:
                killpg(proc.pid, signal_mod.SIGKILL)
            except OSError:
                pass
    try:
        proc.kill()
    except OSError:
        pass


def _drain_after_kill(proc: subprocess.Popen[bytes]) -> None:
    """Wait briefly for ``proc`` pipes to close after termination."""
    try:
        proc.communicate(timeout=0.2)
    except OSError, ValueError, subprocess.SubprocessError:
        for pipe in (proc.stdin, proc.stdout, proc.stderr):
            if pipe is not None:
                try:
                    pipe.close()
                except OSError:
                    pass
        try:
            proc.wait(timeout=0.1)
        except subprocess.SubprocessError:
            pass


def run_cancellable_subprocess(
    command: str,
    cwd: Path,
    *,
    env: dict[str, str],
    timeout: float = 30,
    input_bytes: bytes | None = None,
    signal: CancellationSignal | None = None,
) -> SubprocessOutcome:
    """Run ``command`` in a shell, polling ``signal`` so aborts kill the process tree."""
    if signal is not None and signal.is_set():
        return SubprocessOutcome(returncode=-1, stdout=b"", stderr=b"", aborted=True)

    proc = subprocess.Popen(
        command,
        shell=True,
        cwd=str(cwd),
        env=env,
        stdin=subprocess.PIPE if input_bytes is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        start_new_session=(os.name != "nt"),
    )
    deadline = time.monotonic() + max(0.0, float(timeout))
    pending_input = input_bytes
    try:
        while True:
            if signal is not None and signal.is_set():
                _kill_process_tree(proc)
                _drain_after_kill(proc)
                return SubprocessOutcome(returncode=-1, stdout=b"", stderr=b"", aborted=True)

            remaining = deadline - time.monotonic()
            if remaining <= 0:
                _kill_process_tree(proc)
                _drain_after_kill(proc)
                return SubprocessOutcome(returncode=-1, stdout=b"", stderr=b"", timed_out=True)

            wait_slice = min(_POLL_INTERVAL_S, remaining) if signal is not None else remaining
            try:
                stdout_b, stderr_b = proc.communicate(input=pending_input, timeout=wait_slice)
                return SubprocessOutcome(
                    returncode=proc.returncode or 0,
                    stdout=stdout_b or b"",
                    stderr=stderr_b or b"",
                )
            except subprocess.TimeoutExpired:
                pending_input = None
    except BaseException:
        _kill_process_tree(proc)
        _drain_after_kill(proc)
        raise


def run_sync(
    command: str,
    cwd: Path,
    timeout: int = 30,
    *,
    signal: CancellationSignal | None = None,
) -> str:
    """Run ``command`` synchronously in ``cwd`` with ``MINIMAL_ENV`` and return truncated output."""
    outcome = run_cancellable_subprocess(
        command,
        cwd,
        env=MINIMAL_ENV,
        timeout=timeout,
        signal=signal,
    )
    if outcome.aborted:
        return "error: command interrupted by user"
    if outcome.timed_out:
        return f"error: command timed out after {timeout}s"

    output = decode_subprocess_output(outcome.stdout)
    if outcome.stderr:
        stderr_text = decode_subprocess_output(outcome.stderr)
        if stderr_text.strip():
            output += "\n[stderr]\n" + stderr_text

    truncated = truncate_output(output.strip(), max_chars=_BASH_OUTPUT_MAX_CHARS)
    if outcome.returncode != 0:
        return f"exit code {outcome.returncode}\n{truncated}"
    return truncated if truncated else "(no output)"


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
