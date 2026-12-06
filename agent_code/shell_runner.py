"""Async and background shell command execution in an isolated minimal environment."""

from __future__ import annotations

import asyncio
import locale
import os
import signal as signal_mod
import subprocess
import threading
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
    """Result of running a subprocess with timeout and abort polling."""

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


def _kill_process_tree(proc: asyncio.subprocess.Process) -> None:
    """Terminate ``proc`` and any child processes it spawned."""
    if proc.returncode is not None:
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


async def _abort_watcher(signal: CancellationSignal) -> None:
    """Await until ``signal`` fires, polling so the race re-arms on each interval."""
    while not signal.is_set():
        await asyncio.sleep(_POLL_INTERVAL_S)


async def run_cancellable_subprocess(
    command: str,
    cwd: Path,
    *,
    env: dict[str, str],
    timeout: float = 30,
    input_bytes: bytes | None = None,
    signal: CancellationSignal | None = None,
) -> SubprocessOutcome:
    """Run ``command`` in a shell, racing ``signal`` and ``timeout`` to kill the process tree."""
    if signal is not None and signal.is_set():
        return SubprocessOutcome(returncode=-1, stdout=b"", stderr=b"", aborted=True)

    proc = await asyncio.create_subprocess_exec(
        "/bin/bash" if os.name != "nt" else "bash",
        "-c",
        command,
        cwd=str(cwd),
        env=env,
        stdin=asyncio.subprocess.PIPE if input_bytes is not None else asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        start_new_session=(os.name != "nt"),
    )
    communicate = asyncio.ensure_future(proc.communicate(input=input_bytes))
    watchers: list[asyncio.Future[None]] = []
    if signal is not None:
        watchers.append(asyncio.ensure_future(_abort_watcher(signal)))
    try:
        done, _ = await asyncio.wait(
            [communicate, *watchers],
            timeout=max(0.0, float(timeout)),
            return_when=asyncio.FIRST_COMPLETED,
        )

        aborted = signal is not None and signal.is_set()
        if communicate not in done:
            _kill_process_tree(proc)
            try:
                stdout_b, stderr_b = await asyncio.wait_for(communicate, timeout=0.5)
            except (asyncio.TimeoutError, OSError, ValueError):
                communicate.cancel()
                stdout_b, stderr_b = b"", b""
            if aborted:
                return SubprocessOutcome(returncode=-1, stdout=b"", stderr=b"", aborted=True)
            return SubprocessOutcome(
                returncode=-1, stdout=b"", stderr=b"", timed_out=True
            )

        stdout_b, stderr_b = communicate.result()
        return SubprocessOutcome(
            returncode=proc.returncode or 0,
            stdout=stdout_b or b"",
            stderr=stderr_b or b"",
        )
    except BaseException:
        _kill_process_tree(proc)
        communicate.cancel()
        raise
    finally:
        for watcher in watchers:
            watcher.cancel()


async def run_sync(
    command: str,
    cwd: Path,
    timeout: int = 30,
    *,
    signal: CancellationSignal | None = None,
) -> str:
    """Run ``command`` in ``cwd`` with ``MINIMAL_ENV`` and return truncated output."""
    outcome = await run_cancellable_subprocess(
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

    out_f = out_path.open("w", encoding="utf-8", errors="replace")
    err_f = err_path.open("w", encoding="utf-8", errors="replace")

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
