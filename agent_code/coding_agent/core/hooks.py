"""Lifecycle hooks (PreToolUse, PostToolUse, Stop) configured via ``hooks.json``."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from rich.console import Console

from agent_code.llm import CancellationSignal

from .shell import decode_subprocess_output, run_cancellable_subprocess

HOOKS_FILE = "hooks.json"
console = Console()


def load_hooks(cwd: Path) -> dict[str, list[dict[str, Any]]]:
    """Load hook definitions from ``<cwd>/hooks.json`` (returns ``{}`` if missing or invalid)."""
    file_path = cwd / HOOKS_FILE
    if not file_path.exists():
        return {}
    try:
        with file_path.open(encoding="utf-8") as f:
            data = json.load(f)
            return data.get("hooks", data)
    except (json.JSONDecodeError, OSError) as exc:
        console.print(f"[yellow][hook warning] failed to load {file_path}: {exc}[/yellow]")
        return {}


def _matches_tool_pattern(tool_name: str, matcher: str) -> bool:
    """Return True if ``tool_name`` matches ``matcher`` (``"*"``, exact name, or ``"a|b"``)."""
    if matcher == "*":
        return True
    if "|" in matcher:
        return tool_name in matcher.split("|")
    return matcher == tool_name


def _extract_hook_commands(entry: dict[str, Any]) -> list[str]:
    """Extract shell command strings from a hook configuration entry."""
    if "run" in entry:
        return [entry["run"]]
    commands: list[str] = []
    for item in entry.get("hooks", []):
        if isinstance(item, dict) and item.get("type") == "command":
            cmd = item.get("command", "")
            if cmd:
                commands.append(cmd)
    return commands


async def _run_hook_command(
    command: str,
    input_data: dict[str, Any],
    cwd: Path,
    timeout: int = 30,
    *,
    signal: CancellationSignal | None = None,
) -> tuple[bool, str]:
    """Execute a hook command with ``input_data`` on stdin as UTF-8 JSON."""
    try:
        env = os.environ.copy()
        env.setdefault("PYTHONIOENCODING", "utf-8")
        outcome = await run_cancellable_subprocess(
            command,
            cwd,
            env=env,
            timeout=timeout,
            input_bytes=json.dumps(input_data, ensure_ascii=False).encode("utf-8"),
            signal=signal,
        )
        if outcome.aborted:
            return False, "hook interrupted by user"
        if outcome.timed_out:
            return False, "hook time out"
        output = (
            decode_subprocess_output(outcome.stdout).strip()
            or decode_subprocess_output(outcome.stderr).strip()
        )
        return outcome.returncode == 0, output
    except Exception as exc:
        return False, f"hook execution error: {exc}"


async def run_tool_hooks(
    event: str,
    tool_name: str,
    tool_input: dict[str, Any],
    cwd: Path,
    tool_result: str = "",
    *,
    signal: CancellationSignal | None = None,
) -> list[dict[str, Any]]:
    """Run all hooks matching ``tool_name`` for a tool lifecycle event (PreToolUse/PostToolUse)."""
    config = load_hooks(cwd)
    results: list[dict[str, Any]] = []
    for entry in config.get(event, []):
        if not _matches_tool_pattern(tool_name, entry.get("matcher", "*")):
            continue
        for cmd in _extract_hook_commands(entry):
            if signal is not None and signal.is_set():
                return results
            payload = {
                "event": event,
                "tool_name": tool_name,
                "tool_input": tool_input,
                "tool_result": tool_result,
                "cwd": str(cwd),
            }
            success, output = await _run_hook_command(cmd, payload, cwd, signal=signal)
            results.append(
                {
                    "event": event,
                    "tool": tool_name,
                    "command": cmd,
                    "success": success,
                    "output": output,
                }
            )
    return results


async def run_event_hooks(
    event: str,
    payload: dict[str, Any],
    cwd: Path,
    *,
    signal: CancellationSignal | None = None,
) -> list[dict[str, Any]]:
    """Run non-tool lifecycle hooks (such as ``Stop``) with ``payload`` on stdin."""
    config = load_hooks(cwd)
    results: list[dict[str, Any]] = []
    for entry in config.get(event, []):
        if entry.get("matcher", "*") not in ("*", ""):
            continue
        for cmd in _extract_hook_commands(entry):
            if signal is not None and signal.is_set():
                return results
            success, output = await _run_hook_command(cmd, payload, cwd, signal=signal)
            results.append(
                {
                    "event": event,
                    "command": cmd,
                    "success": success,
                    "output": output,
                }
            )
    return results
