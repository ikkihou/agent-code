"""Three-tier tool permission policy (allow / ask / deny) driven by tool metadata."""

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
    tool: Any = None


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

_ALWAYS_ASK_TOOLS: frozenset[str] = frozenset(
    {
        "ask_user_question",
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


def check_bash_permission(args: dict[str, Any], _cwd: Path) -> PermissionDecision | None:
    """Dynamic permission checker for shell commands: deny dangerous patterns, allow read-only commands."""
    danger_reason = _find_dangerous_command_reason(str(args.get("command", "")))
    if danger_reason:
        return PermissionDecision("deny", f"Dangerous command blocked: {danger_reason}")
    if _bash_is_read_only(args):
        return PermissionDecision("allow")
    return None


def decide_permission(request: PermissionRequest, tool: Any = None) -> PermissionDecision:
    """Evaluate a tool call against the active permission mode using tool metadata."""
    tool_name = request.tool_name
    mode = request.mode
    effective_tool = tool if tool is not None else request.tool

    is_read_only = (
        bool(getattr(effective_tool, "is_read_only", False)) or tool_name in _READONLY_TOOLS
    )
    plan_allowed = (
        bool(getattr(effective_tool, "plan_allowed", False)) or tool_name in _PLAN_ALLOWED_WRITES
    )
    low_risk_write = (
        bool(getattr(effective_tool, "low_risk_write", False)) or tool_name in _LOW_RISK_WRITES
    )
    requires_ask = (
        bool(getattr(effective_tool, "requires_ask", False)) or tool_name in _ASK_TOOLS
    )
    always_ask = (
        bool(getattr(effective_tool, "always_ask", False)) or tool_name in _ALWAYS_ASK_TOOLS
    )
    checker = getattr(effective_tool, "permission_checker", None)
    if checker is None and tool_name == "bash":
        checker = check_bash_permission

    if always_ask:
        return PermissionDecision("ask")

    if mode == "fullAccess":
        return PermissionDecision("allow")

    if requires_ask:
        return PermissionDecision("ask")

    dynamic_allow = False
    if callable(checker):
        checked = checker(request.args, request.cwd)
        if isinstance(checked, PermissionDecision):
            if checked.behavior == "deny":
                return checked
            if checked.behavior == "allow":
                dynamic_allow = True

    effective_read_only = is_read_only or dynamic_allow

    if mode == "plan":
        if effective_read_only or plan_allowed:
            return PermissionDecision("allow")
        return PermissionDecision(
            "deny",
            f"plan mode: {tool_name} is not allowed. Only read-only tools can run in plan mode.",
        )

    if effective_read_only or low_risk_write:
        return PermissionDecision("allow")

    return PermissionDecision("ask")
