"""Three-tier tool permission policy (allow / ask / deny) across permission modes."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from .command_safety import is_read_only_command

PermissionBehavior = Literal["allow", "ask", "deny"]


@dataclass
class PermissionRequest:
    """Context required to evaluate whether a tool call may run."""

    tool_name: str
    args: dict[str, Any]
    mode: str
    cwd: Path


@dataclass
class PermissionDecision:
    """Outcome of a permission check: ``allow``, ``ask``, or ``deny``."""

    behavior: PermissionBehavior
    message: str | None = None


_DANGEROUS_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"rm\s+-rf", "rm -rf is destructive"),
    (r"rm\s+-fr", "rm -fr is destructive"),
    (r"\bsudo\b", "sudo grants root access"),
    (r"chmod\s+-R", "chmod -R is recursive permission change"),
    (
        r"(curl|wget).*\|.*(sh|bash|zsh)\b",
        "downloaded script execution may execute untrusted code",
    ),
    (r"git\s+push\s+.*--force", "git push --force overwrites remote history"),
    (r"git\s+push\s+-f", "git push -f overwrites remote history"),
    (r"\bgit\s+push\b", "git push publishes local changes to a remote"),
    (r"git\s+reset\s+--hard", "git reset --hard discards uncommitted changes"),
)

_READONLY_TOOLS: frozenset[str] = frozenset(
    {
        "read_file",
        "list_files",
        "glob",
        "grep",
        "memory_recall",
        "cron_list",
    }
)

_PLAN_ALLOWED_WRITES: frozenset[str] = frozenset(
    {
        "enter_plan_mode",
        "exit_plan_mode",
        "todo_write",
    }
)

_LOW_RISK_WRITES: frozenset[str] = frozenset(
    {
        "memory_write",
        "cron_create",
        "cron_cancel",
        "todo_write",
        "enter_plan_mode",
        "exit_plan_mode",
    }
)

_ASK_TOOLS: frozenset[str] = frozenset(
    {
        "ask_user_question",
        "web_fetch",
        "web_search",
    }
)


def _find_dangerous_command_reason(command: str) -> str | None:
    """Return a human-readable reason if ``command`` matches a dangerous shell pattern."""
    for pattern, reason in _DANGEROUS_PATTERNS:
        if re.search(pattern, command, re.IGNORECASE):
            return reason
    return None


def _bash_is_read_only(args: dict[str, Any]) -> bool:
    """True when a foreground ``bash`` call is confidently read-only."""
    if bool(args.get("background", False)):
        return False
    return is_read_only_command(str(args.get("command", "")))


def decide_permission(request: PermissionRequest) -> PermissionDecision:
    """Evaluate a tool call against the active permission mode (default/plan/fullAccess)."""
    tool_name = request.tool_name
    mode = request.mode

    if mode == "fullAccess":
        if tool_name == "ask_user_question":
            return PermissionDecision("ask")
        return PermissionDecision("allow")

    if tool_name in _ASK_TOOLS:
        return PermissionDecision("ask")

    if tool_name == "bash":
        danger_reason = _find_dangerous_command_reason(str(request.args.get("command", "")))
        if danger_reason:
            return PermissionDecision("deny", f"Dangerous command blocked: {danger_reason}")

    read_only_bash = tool_name == "bash" and _bash_is_read_only(request.args)

    if mode == "plan":
        if tool_name in _READONLY_TOOLS or tool_name in _PLAN_ALLOWED_WRITES or read_only_bash:
            return PermissionDecision("allow")
        return PermissionDecision(
            "deny",
            f"plan mode: {tool_name} is not allowed. Only read-only tools can run in plan mode.",
        )

    if tool_name in _READONLY_TOOLS or read_only_bash:
        return PermissionDecision("allow")

    if tool_name in _LOW_RISK_WRITES:
        return PermissionDecision("allow")

    return PermissionDecision("ask")
