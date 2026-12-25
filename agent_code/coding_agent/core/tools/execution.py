"""Product tool execution policies, confirmation hooks, and single-tool dispatch."""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from agent_code.agent import (
    AfterToolCallContext,
    AfterToolCallFn,
    AfterToolCallResult,
    BeforeToolCallContext,
    BeforeToolCallFn,
    BeforeToolCallResult,
    ToolRegistry,
    lookup_tool,
    outcome_to_tool_result_message,
    partition_tool_calls,
    run_tool_call,
)
from agent_code.agent import (
    Tool as BaseTool,
)
from agent_code.llm import (
    CancellationSignal,
    ToolCall,
    ToolResult,
    calls_from_blocks,
    tool_result_message,
    tool_use_blocks,
)
from agent_code.presentation import (
    CommandPreview,
    DiffPreview,
    Line,
    ToolCallCompleted,
    ToolCallStarted,
    Wire,
    render_diff,
)

from ..approval import (
    confirm_command,
    confirm_edit,
    confirm_plan,
    confirm_tool_use,
    prompt_single_choice,
)
from ..filesystem import (
    apply_single_replace,
    check_mtime_conflict,
    ensure_read_before_edit,
    read_text_file,
    resolve_in_cwd,
)
from ..hooks import run_tool_hooks
from ..permissions import PermissionRequest, check_bash_permission, decide_permission
from ..state import RuntimeState
from .context import ToolContext
from .tool import Tool

DIFF_PROMPT_MAX_LINES = 30
CALL_DETAIL_MAX_CHARS = 8000


@dataclass(frozen=True)
class EditPreview:
    """Validated file content before and after a pending write or edit."""

    path: str
    old_content: str
    new_content: str


def _truncate_diff(diff: str, max_lines: int = DIFF_PROMPT_MAX_LINES) -> str:
    """Clip a rendered unified diff to ``max_lines`` for confirmation previews."""
    lines = diff.splitlines()
    if len(lines) <= max_lines:
        return diff
    shown = "\n".join(lines[:max_lines])
    return f"{shown}\n... ({len(lines) - max_lines} lines omitted)"


async def approve_plan(state: RuntimeState, plan_text: str) -> bool:
    """Ask the user to approve ``plan_text``; on approval, return to ``default`` mode."""
    if state.abort_event.is_set():
        return False
    if await confirm_plan(state, plan_text) and not state.abort_event.is_set():
        state.set_permission_mode("default")
        return True
    return False


def _resolve_edit_path(
    args: dict[str, Any],
    ctx: ToolContext,
) -> tuple[Path | None, str, str, str | None]:
    path_str = str(args.get("file_path", ""))
    if not path_str:
        return None, "", "", "error: missing required argument 'file_path'"
    try:
        path = resolve_in_cwd(ctx.cwd, path_str)
    except (ValueError, OSError) as exc:
        return None, path_str, "", f"error: {exc}"
    old_content = read_text_file(path)[0] if path.exists() else ""
    return path, path_str, old_content, None


def preflight_file_write(
    args: dict[str, Any],
    ctx: ToolContext,
) -> tuple[EditPreview | None, str | None]:
    """Validate read-before-edit and mtime state for an existing file before ``file_write``."""
    path, path_str, old_content, err = _resolve_edit_path(args, ctx)
    if err is not None or path is None:
        return None, err
    if path.exists():
        conflict = ensure_read_before_edit(ctx.read_state, path) or check_mtime_conflict(
            ctx.read_state, path
        )
        if conflict is not None:
            return None, conflict
    new_content = str(args.get("content", ""))
    return EditPreview(path=path_str, old_content=old_content, new_content=new_content), None


def preflight_file_edit(
    args: dict[str, Any],
    ctx: ToolContext,
) -> tuple[EditPreview | None, str | None]:
    """Validate file existence, read-before-edit, mtime, and replacement for ``file_edit``."""
    path, path_str, old_content, err = _resolve_edit_path(args, ctx)
    if err is not None or path is None:
        return None, err
    if not path.exists():
        return None, f"error: file does not exist: {path_str}"
    conflict = ensure_read_before_edit(ctx.read_state, path) or check_mtime_conflict(
        ctx.read_state, path
    )
    if conflict is not None:
        return None, conflict

    new_content, replace_err = apply_single_replace(
        old_content,
        str(args.get("old_string", "")),
        str(args.get("new_string", "")),
        bool(args.get("replace_all", False)),
    )
    if replace_err is not None:
        return None, replace_err
    return EditPreview(path=path_str, old_content=old_content, new_content=new_content or ""), None


async def confirm_file_change(
    call: ToolCall,
    preview: EditPreview | None,
    _ctx: ToolContext,
    state: RuntimeState,
    wire: Wire,
) -> tuple[ToolResult | None, str]:
    """Emit ``DiffPreview`` and prompt the user to confirm a file edit or write."""
    if preview is None:
        return None, ""
    wire.send(
        DiffPreview(
            path=preview.path,
            old=preview.old_content,
            new=preview.new_content,
        )
    )
    diff = _truncate_diff(
        render_diff(
            preview.old_content,
            preview.new_content,
            preview.path,
            markup=False,
        )
    )
    if not await confirm_edit(state, preview.path, detail=diff):
        return (
            ToolResult(
                tool_call_id=call.id,
                content="error: edit rejected by user",
                is_error=True,
                outcome="declined",
            ),
            "declined",
        )
    return None, ""


async def confirm_bash_command(
    call: ToolCall,
    _preview: Any,
    _ctx: ToolContext,
    state: RuntimeState,
    wire: Wire,
) -> tuple[ToolResult | None, str]:
    """Emit ``CommandPreview`` and prompt the user to confirm a shell command."""
    command = str(call.arguments.get("command", ""))
    wire.send(CommandPreview(command=command))
    if not await confirm_command(state, command):
        return (
            ToolResult(
                tool_call_id=call.id,
                content="error: command rejected by user",
                is_error=True,
                outcome="declined",
            ),
            "declined",
        )
    return None, ""


async def confirm_web_tool(
    call: ToolCall,
    _preview: Any,
    _ctx: ToolContext,
    state: RuntimeState,
    _wire: Wire,
) -> tuple[ToolResult | None, str]:
    """Prompt the user to confirm an outbound web fetch or search."""
    detail = str(call.arguments.get("url") or call.arguments.get("query") or call.arguments)
    if not await confirm_tool_use(state, call.name, detail):
        return (
            ToolResult(
                tool_call_id=call.id,
                content="error: tool use rejected by user",
                is_error=True,
                outcome="declined",
            ),
            "declined",
        )
    return None, ""


async def confirm_exit_plan(
    call: ToolCall,
    _preview: Any,
    _ctx: ToolContext,
    state: RuntimeState,
    wire: Wire,
) -> tuple[ToolResult | None, str]:
    """Prompt the user to approve the plan submitted to ``exit_plan_mode``."""
    plan_summary = str(call.arguments.get("plan_summary", ""))
    if not await approve_plan(state, plan_summary):
        if state.abort_event.is_set():
            return (
                ToolResult(
                    tool_call_id=call.id,
                    content="error: interrupted by user",
                    is_error=True,
                ),
                "",
            )
        obs = "Plan not approved. Revise the plan and call exit_plan_mode again"
        wire.send(Line(f"plan rejected: {obs}", kind="warning"))
        return (
            ToolResult(
                tool_call_id=call.id,
                content=obs,
                is_error=True,
                outcome="declined",
            ),
            "declined",
        )
    return None, ""


async def intercept_ask_user_question(
    call: ToolCall,
    _ctx: ToolContext,
    state: RuntimeState,
    _wire: Wire,
) -> ToolResult | None:
    """Present ``ask_user_question`` options via the UI choice prompt and return the user's answer."""
    options = call.arguments.get("options", [])
    labels = [str(o) for o in options] if isinstance(options, list) else []
    selected = await prompt_single_choice(
        state, str(call.arguments.get("prompt", "")), labels
    )
    content = (
        "User skipped the question." if selected is None else f'User selected: "{selected}"'
    )
    return ToolResult(tool_call_id=call.id, content=content, is_error=False)


@dataclass(frozen=True)
class ToolPolicy:
    """Declarative policy metadata attached to a tool or resolved from the default policy table."""

    is_read_only: bool = False
    plan_allowed: bool = False
    low_risk_write: bool = False
    requires_ask: bool = False
    always_ask: bool = False
    plan_boundary: bool = False
    permission_checker: Callable[[dict[str, Any], Path], Any] | None = None
    preflight: Callable[[dict[str, Any], ToolContext], tuple[Any, str | None]] | None = None
    confirm: Callable[..., Awaitable[tuple[ToolResult | None, str]]] | None = None
    intercept: Callable[..., Awaitable[ToolResult | None]] | None = None


_DEFAULT_TOOL_POLICIES: dict[str, ToolPolicy] = {
    "file_write": ToolPolicy(
        preflight=preflight_file_write,
        confirm=confirm_file_change,
    ),
    "file_edit": ToolPolicy(
        preflight=preflight_file_edit,
        confirm=confirm_file_change,
    ),
    "bash": ToolPolicy(
        permission_checker=check_bash_permission,
        confirm=confirm_bash_command,
    ),
    "web_fetch": ToolPolicy(
        requires_ask=True,
        confirm=confirm_web_tool,
    ),
    "web_search": ToolPolicy(
        requires_ask=True,
        confirm=confirm_web_tool,
    ),
    "enter_plan_mode": ToolPolicy(
        plan_allowed=True,
        low_risk_write=True,
    ),
    "exit_plan_mode": ToolPolicy(
        plan_allowed=True,
        low_risk_write=True,
        plan_boundary=True,
        confirm=confirm_exit_plan,
    ),
    "todo_write": ToolPolicy(
        plan_allowed=True,
        low_risk_write=True,
    ),
    "memory_write": ToolPolicy(
        low_risk_write=True,
    ),
    "cron_create": ToolPolicy(
        low_risk_write=True,
    ),
    "cron_cancel": ToolPolicy(
        low_risk_write=True,
    ),
    "ask_user_question": ToolPolicy(
        requires_ask=True,
        always_ask=True,
        intercept=intercept_ask_user_question,
    ),
    "subagent": ToolPolicy(
        plan_allowed=True,
        low_risk_write=True,
    ),
}


def apply_default_policy(tool: Tool) -> Tool:
    """Populate default policy metadata on ``tool`` if not already specified."""
    default = _DEFAULT_TOOL_POLICIES.get(tool.name)
    if default is None:
        return tool
    return replace(
        tool,
        plan_allowed=tool.plan_allowed or default.plan_allowed,
        low_risk_write=tool.low_risk_write or default.low_risk_write,
        requires_ask=tool.requires_ask or default.requires_ask,
        always_ask=tool.always_ask or default.always_ask,
        plan_boundary=tool.plan_boundary or default.plan_boundary,
        permission_checker=tool.permission_checker or default.permission_checker,
        preflight=tool.preflight or default.preflight,
        confirm=tool.confirm or default.confirm,
        intercept=tool.intercept or default.intercept,
    )


def resolve_tool_policy(tool: BaseTool | None, tool_name: str) -> ToolPolicy:
    """Resolve effective policy metadata by merging ``tool`` fields with default policy metadata."""
    default = _DEFAULT_TOOL_POLICIES.get(tool_name, ToolPolicy())
    if tool is None:
        return default
    return ToolPolicy(
        is_read_only=tool.is_read_only or default.is_read_only,
        plan_allowed=getattr(tool, "plan_allowed", False) or default.plan_allowed,
        low_risk_write=getattr(tool, "low_risk_write", False) or default.low_risk_write,
        requires_ask=getattr(tool, "requires_ask", False) or default.requires_ask,
        always_ask=getattr(tool, "always_ask", False) or default.always_ask,
        plan_boundary=getattr(tool, "plan_boundary", False) or default.plan_boundary,
        permission_checker=(
            getattr(tool, "permission_checker", None) or default.permission_checker
        ),
        preflight=getattr(tool, "preflight", None) or default.preflight,
        confirm=getattr(tool, "confirm", None) or default.confirm,
        intercept=getattr(tool, "intercept", None) or default.intercept,
    )


def format_args_preview(args: dict[str, Any]) -> str:
    """Format tool arguments for compact display, truncating string values longer than 80 chars."""
    preview = {
        key: (value[:80] + "…" if isinstance(value, str) and len(value) > 80 else value)
        for key, value in args.items()
    }
    return str(preview)


def format_args_full(args: dict[str, Any]) -> str:
    """Format full tool arguments for expanded inspection, capped at ``CALL_DETAIL_MAX_CHARS``."""
    text = str(args)
    if len(text) <= CALL_DETAIL_MAX_CHARS:
        return text
    return text[:CALL_DETAIL_MAX_CHARS] + (
        f"\n… ({len(text) - CALL_DETAIL_MAX_CHARS} chars elided)"
    )


def _find_plan_boundary_call_id(
    calls: Sequence[ToolCall],
    tools: ToolRegistry | Sequence[BaseTool],
) -> str | None:
    """Return the call ID of the first tool in ``calls`` marked with ``plan_boundary=True``."""
    for call in calls:
        tool = lookup_tool(tools, call.name)
        if resolve_tool_policy(tool, call.name).plan_boundary:
            return call.id
    return None


def make_product_tool_hooks(
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry | Sequence[BaseTool],
    wire: Wire,
) -> tuple[BeforeToolCallFn, AfterToolCallFn]:
    """Build ``(before_tool_call, after_tool_call)`` implementing permissions, preflight, confirmation, and shell hooks."""

    async def before_tool_call(
        before_ctx: BeforeToolCallContext,
        _signal: CancellationSignal | None = None,
    ) -> BeforeToolCallResult | None:
        call = before_ctx.tool_call
        args = before_ctx.args
        tool = lookup_tool(tools, call.name)
        policy = resolve_tool_policy(tool, call.name)

        if state.permission_mode == "plan":
            turn_calls = calls_from_blocks(tool_use_blocks(before_ctx.assistant_message))
            boundary_id = _find_plan_boundary_call_id(turn_calls, tools)
            if boundary_id is not None and call.id != boundary_id:
                return BeforeToolCallResult(
                    block=True,
                    reason=(
                        "Skipped because exit_plan_mode is waiting for approval. "
                        "Re-issue this tool after approval if needed."
                    ),
                    outcome="skipped",
                )

        decision = decide_permission(
            PermissionRequest(
                tool_name=call.name,
                args=args,
                mode=state.permission_mode,
                cwd=ctx.cwd,
                tool=policy,
            )
        )
        if decision.behavior == "deny":
            return BeforeToolCallResult(
                block=True,
                reason=f"error: {decision.message}",
            )

        pre_hooks = await run_tool_hooks(
            "PreToolUse",
            call.name,
            args,
            ctx.cwd,
            signal=state.abort_event,
        )
        if state.abort_event.is_set():
            return BeforeToolCallResult(
                block=True,
                reason="error: interrupted by user",
            )
        blocked = [h for h in pre_hooks if not h["success"]]
        if blocked:
            msg = "\n".join(f"  [hook] {h['command']}: {h['output']}" for h in blocked)
            return BeforeToolCallResult(
                block=True,
                reason=f"tool blocked by PreToolUse hook:\n{msg}",
            )

        if policy.plan_boundary and policy.confirm is not None:
            err_result, outcome = await policy.confirm(call, None, ctx, state, wire)
            if state.abort_event.is_set():
                return BeforeToolCallResult(
                    block=True,
                    reason="error: interrupted by user",
                )
            if err_result is not None:
                return BeforeToolCallResult(
                    block=True,
                    reason=err_result.content,
                    is_error=err_result.is_error,
                    outcome=outcome,
                )

        preview: Any = None
        if policy.preflight is not None:
            preview, preflight_err = policy.preflight(args, ctx)
            if preflight_err is not None:
                return BeforeToolCallResult(
                    block=True,
                    reason=preflight_err,
                )

        if decision.behavior == "ask":
            if policy.intercept is not None:
                intercepted = await policy.intercept(call, ctx, state, wire)
                if state.abort_event.is_set():
                    return BeforeToolCallResult(
                        block=True,
                        reason="error: interrupted by user",
                    )
                if intercepted is not None:
                    return BeforeToolCallResult(
                        block=True,
                        reason=intercepted.content,
                        is_error=intercepted.is_error,
                        outcome=intercepted.outcome,
                    )
            if policy.confirm is not None:
                err_result, outcome = await policy.confirm(call, preview, ctx, state, wire)
                if state.abort_event.is_set():
                    return BeforeToolCallResult(
                        block=True,
                        reason="error: interrupted by user",
                    )
                if err_result is not None:
                    return BeforeToolCallResult(
                        block=True,
                        reason=err_result.content,
                        is_error=err_result.is_error,
                        outcome=outcome,
                    )

        return None

    async def after_tool_call(
        after_ctx: AfterToolCallContext,
        _signal: CancellationSignal | None = None,
    ) -> AfterToolCallResult | None:
        is_aborted = state.abort_event.is_set()
        if is_aborted and not after_ctx.is_error:
            return AfterToolCallResult(is_error=True)
        return None

    return before_tool_call, after_tool_call


async def run_post_tool_hooks(
    call: ToolCall,
    result_content: str,
    is_error: bool,
    ctx: ToolContext,
    state: RuntimeState,
    wire: Wire,
) -> None:
    """Run ``PostToolUse`` shell hooks after ``ToolCallCompleted`` has been emitted."""
    if is_error or state.abort_event.is_set():
        return
    try:
        post_hooks = await run_tool_hooks(
            "PostToolUse",
            call.name,
            call.arguments,
            ctx.cwd,
            tool_result=result_content,
            signal=state.abort_event,
        )
    except Exception as exc:
        wire.send(Line(f"hook: PostToolUse {call.name} warning: {exc}", kind="warning"))
        post_hooks = []
    for hook in post_hooks:
        status = "ok" if hook["success"] else f"warning: {hook['output']}"
        wire.send(Line(f"hook: PostToolUse {call.name} {status}", kind="hook"))


def _effective_tools_for_call(
    tools: ToolRegistry,
    call_name: str,
) -> ToolRegistry | list[BaseTool]:
    """Include a synthetic harness tool when ``call_name`` has an ``intercept`` policy."""
    if tools.get(call_name) is not None:
        return tools
    policy = _DEFAULT_TOOL_POLICIES.get(call_name)
    if policy is None or policy.intercept is None:
        return tools

    async def _noop(_args: dict[str, Any], _ctx: ToolContext) -> str:
        return ""

    return [
        *tools.list(),
        Tool(
            name=call_name,
            description=call_name,
            run=_noop,
            requires_ask=policy.requires_ask,
            always_ask=policy.always_ask,
            intercept=policy.intercept,
        ),
    ]


def _send_tool_completed(
    wire: Wire,
    call: ToolCall,
    msg: dict[str, Any],
) -> dict[str, Any]:
    wire.send(
        ToolCallCompleted(
            call_id=call.id,
            name=call.name,
            is_error=bool(msg.get("is_error", False)),
            outcome=str(msg.get("outcome", "")),
            result=str(msg.get("content", "")),
        )
    )
    return msg


async def execute_one_tool_call(
    call: ToolCall,
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry,
    wire: Wire,
) -> dict[str, Any]:
    """Execute one tool call through ``run_tool_call`` and return its ``ToolResultMessage``."""
    wire.send(
        ToolCallStarted(
            call_id=call.id,
            name=call.name,
            args_preview=format_args_preview(call.arguments),
            args_full=format_args_full(call.arguments),
        )
    )
    effective_tools = _effective_tools_for_call(tools, call.name)
    before_hook, after_hook = make_product_tool_hooks(ctx, state, effective_tools, wire)
    outcome = await run_tool_call(
        call,
        tools=effective_tools,
        tool_context=ctx,
        before_tool_call=before_hook,
        after_tool_call=after_hook,
        signal=state.abort_event,
    )
    msg = outcome_to_tool_result_message(outcome)
    _send_tool_completed(wire, call, msg)
    await run_post_tool_hooks(
        call,
        outcome.result.content,
        outcome.is_error,
        ctx,
        state,
        wire,
    )
    return msg


def fail_truncated_tool_calls(
    calls: list[ToolCall],
    wire: Wire,
) -> list[dict[str, Any]]:
    """Return an error ``ToolResultMessage`` for every call in an output-truncated turn."""
    messages: list[dict[str, Any]] = []
    for call in calls:
        wire.send(
            ToolCallStarted(
                call_id=call.id,
                name=call.name,
                args_preview=format_args_preview(call.arguments),
                args_full=format_args_full(call.arguments),
            )
        )
        msg = tool_result_message(
            call.id,
            f'Tool call "{call.name}" was not executed: the response hit the '
            "output token limit, so its arguments may be truncated. "
            "Re-issue the tool call with complete arguments.",
            tool_name=call.name,
            is_error=True,
            outcome="skipped",
        )
        messages.append(_send_tool_completed(wire, call, msg))
    return messages


async def execute_plan_boundary_calls(
    calls: list[ToolCall],
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry,
    wire: Wire,
) -> list[dict[str, Any]] | None:
    """In plan mode, run a ``plan_boundary`` tool alone and mark sibling calls as skipped."""
    if state.permission_mode != "plan":
        return None
    boundary_id = _find_plan_boundary_call_id(calls, tools)
    if boundary_id is None:
        return None

    messages: list[dict[str, Any]] = []
    for call in calls:
        if call.id == boundary_id:
            messages.append(await execute_one_tool_call(call, ctx, state, tools, wire))
            continue
        skipped_content = (
            "Skipped because exit_plan_mode is waiting for approval. "
            "Re-issue this tool after approval if needed."
        )
        msg = tool_result_message(
            call.id,
            skipped_content,
            tool_name=call.name,
            is_error=True,
            outcome="skipped",
        )
        messages.append(_send_tool_completed(wire, call, msg))
    return messages


__all__ = [
    "CALL_DETAIL_MAX_CHARS",
    "DIFF_PROMPT_MAX_LINES",
    "EditPreview",
    "ToolPolicy",
    "_truncate_diff",
    "apply_default_policy",
    "approve_plan",
    "execute_one_tool_call",
    "execute_plan_boundary_calls",
    "fail_truncated_tool_calls",
    "format_args_full",
    "format_args_preview",
    "make_product_tool_hooks",
    "partition_tool_calls",
    "resolve_tool_policy",
    "run_post_tool_hooks",
]
