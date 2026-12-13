"""Single-tool execution pipeline: permissions, hooks, edit preflight, confirmation, and batching."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .approval import (
    confirm_command,
    confirm_edit,
    confirm_plan,
    confirm_tool_use,
    prompt_single_choice,
    render_diff,
)
from .fs_safety import (
    apply_single_replace,
    check_mtime_conflict,
    ensure_read_before_edit,
    read_text_file,
    resolve_in_cwd,
)
from .hooks import run_tool_hooks
from .llm import ToolCall
from .llm.types import make_tool_result_block
from .llm.validation import ToolArgumentError, validate_tool_arguments
from .permissions import PermissionRequest, decide_permission
from .runtime import RuntimeState
from .tools import ToolContext, ToolRegistry
from .wire import CommandPreview, DiffPreview, Line, ToolCallCompleted, ToolCallStarted, Wire

DIFF_PROMPT_MAX_LINES = 30
CALL_DETAIL_MAX_CHARS = 8000
TOOL_ERROR_MAX_CHARS = 2000


@dataclass(frozen=True)
class EditPreview:
    """Validated file content before and after a pending write or edit."""

    path: str
    old_content: str
    new_content: str


def _error_block(tool_call_id: str, content: str) -> dict[str, Any]:
    """Build an error ``tool_result`` content block."""
    return make_tool_result_block(tool_call_id, content, is_error=True)


def _exception_block(tool_call_id: str, exc: BaseException) -> dict[str, Any]:
    """Build an error ``tool_result`` for a tool that raised instead of returning.

    A crash inside one tool must not end the run: the model gets the failure as a
    normal tool result and can correct course.
    """
    detail = str(exc).strip() or exc.__class__.__name__
    if len(detail) > TOOL_ERROR_MAX_CHARS:
        detail = (
            detail[:TOOL_ERROR_MAX_CHARS]
            + f"… ({len(detail) - TOOL_ERROR_MAX_CHARS} chars elided)"
        )
    return _error_block(tool_call_id, f"error: tool raised {exc.__class__.__name__}: {detail}")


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


def _validate_file_write(
    path: Path,
    path_str: str,
    old_content: str,
    args: dict[str, Any],
    ctx: ToolContext,
) -> tuple[EditPreview | None, str | None]:
    """Validate read-before-edit and mtime state for an existing file before ``file_write``."""
    if path.exists():
        err = ensure_read_before_edit(ctx.read_state, path) or check_mtime_conflict(
            ctx.read_state, path
        )
        if err is not None:
            return None, err
    new_content = str(args.get("content", ""))
    return EditPreview(path=path_str, old_content=old_content, new_content=new_content), None


def _validate_file_edit(
    path: Path,
    path_str: str,
    old_content: str,
    args: dict[str, Any],
    ctx: ToolContext,
) -> tuple[EditPreview | None, str | None]:
    """Validate file existence, read-before-edit, mtime, and string replacement for ``file_edit``."""
    if not path.exists():
        return None, f"error: file does not exist: {path_str}"
    err = ensure_read_before_edit(ctx.read_state, path) or check_mtime_conflict(
        ctx.read_state, path
    )
    if err is not None:
        return None, err

    new_content, replace_err = apply_single_replace(
        old_content,
        str(args.get("old_string", "")),
        str(args.get("new_string", "")),
        bool(args.get("replace_all", False)),
    )
    if replace_err is not None:
        return None, replace_err
    return EditPreview(path=path_str, old_content=old_content, new_content=new_content or ""), None


def _edit_preflight(call: ToolCall, ctx: ToolContext) -> tuple[EditPreview | None, str | None]:
    """Run read-before-edit validation and build an EditPreview for ``file_write``/``file_edit``."""
    path_str = str(call.arguments.get("file_path", ""))
    if not path_str:
        return None, "error: missing required argument 'file_path'"
    try:
        path = resolve_in_cwd(ctx.cwd, path_str)
    except (ValueError, OSError) as exc:
        return None, f"error: {exc}"

    old_content = read_text_file(path)[0] if path.exists() else ""
    if call.name == "file_write":
        return _validate_file_write(path, path_str, old_content, call.arguments, ctx)
    return _validate_file_edit(path, path_str, old_content, call.arguments, ctx)


async def _confirm_or_intercept_ask(
    call: ToolCall,
    edit_preview: EditPreview | None,
    state: RuntimeState,
    wire: Wire,
) -> tuple[dict[str, Any] | None, bool]:
    """Prompt the user for tool approval or answer ``ask_user_question``."""
    if call.name in ("file_write", "file_edit") and edit_preview is not None:
        wire.send(
            DiffPreview(
                path=edit_preview.path,
                old=edit_preview.old_content,
                new=edit_preview.new_content,
            )
        )
        diff = _truncate_diff(
            render_diff(
                edit_preview.old_content,
                edit_preview.new_content,
                edit_preview.path,
                markup=False,
            )
        )
        if not await confirm_edit(state, edit_preview.path, detail=diff):
            return _error_block(call.id, "error: edit rejected by user"), True
    elif call.name == "bash":
        command = str(call.arguments.get("command", ""))
        wire.send(CommandPreview(command=command))
        if not await confirm_command(state, command):
            return _error_block(call.id, "error: command rejected by user"), True
    elif call.name in ("web_fetch", "web_search"):
        detail = str(call.arguments.get("url") or call.arguments.get("query") or call.arguments)
        if not await confirm_tool_use(state, call.name, detail):
            return _error_block(call.id, "error: tool use rejected by user"), True
    elif call.name == "ask_user_question":
        options = call.arguments.get("options", [])
        labels = [str(o) for o in options] if isinstance(options, list) else []
        selected = await prompt_single_choice(
            state, str(call.arguments.get("prompt", "")), labels
        )
        content = (
            "User skipped the question." if selected is None else f'User selected: "{selected}"'
        )
        return make_tool_result_block(call.id, content, is_error=False), False
    return None, False


def _format_args_preview(args: dict[str, Any]) -> str:
    """Format tool arguments for compact display, truncating string values longer than 80 chars."""
    preview = {
        key: (value[:80] + "…" if isinstance(value, str) and len(value) > 80 else value)
        for key, value in args.items()
    }
    return str(preview)


def _format_args_full(args: dict[str, Any]) -> str:
    """Format full tool arguments for expanded inspection, capped at ``CALL_DETAIL_MAX_CHARS``."""
    text = str(args)
    if len(text) <= CALL_DETAIL_MAX_CHARS:
        return text
    return text[:CALL_DETAIL_MAX_CHARS] + (
        f"\n… ({len(text) - CALL_DETAIL_MAX_CHARS} chars elided)"
    )


def _complete_call(
    wire: Wire,
    call: ToolCall,
    block: dict[str, Any],
    *,
    outcome: str = "",
) -> dict[str, Any]:
    """Emit ``ToolCallCompleted`` on ``wire`` and return the settled ``tool_result`` block."""
    wire.send(
        ToolCallCompleted(
            call_id=call.id,
            name=call.name,
            is_error=bool(block.get("is_error")),
            outcome=outcome,
            result=str(block.get("content", "")),
        )
    )
    return block


async def _execute_tool_call(
    call: ToolCall,
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry,
    wire: Wire,
) -> dict[str, Any]:
    """Run one tool call through permissions, hooks, preflight, and confirmation."""
    wire.send(
        ToolCallStarted(
            call_id=call.id,
            name=call.name,
            args_preview=_format_args_preview(call.arguments),
            args_full=_format_args_full(call.arguments),
        )
    )

    if state.abort_event.is_set():
        return _complete_call(
            wire,
            call,
            _error_block(call.id, "error: interrupted by user"),
            outcome="skipped",
        )

    # Arguments are checked before the permission decision, which reads them.
    if call.arguments_error:
        return _complete_call(
            wire,
            call,
            _error_block(call.id, f'Invalid arguments for tool "{call.name}": {call.arguments_error}'),
        )
    tool = tools.get(call.name)
    if tool is not None:
        try:
            validate_tool_arguments(tool.name, tool.parameters, call.arguments)
        except ToolArgumentError as exc:
            return _complete_call(wire, call, _error_block(call.id, str(exc)))

    decision = decide_permission(
        PermissionRequest(
            tool_name=call.name,
            args=call.arguments,
            mode=state.permission_mode,
            cwd=ctx.cwd,
        )
    )
    if decision.behavior == "deny":
        return _complete_call(wire, call, _error_block(call.id, f"error: {decision.message}"))

    pre_hooks = await run_tool_hooks(
        "PreToolUse",
        call.name,
        call.arguments,
        ctx.cwd,
        signal=state.abort_event,
    )
    if state.abort_event.is_set():
        return _complete_call(
            wire,
            call,
            _error_block(call.id, "error: interrupted by user"),
        )
    blocked = [h for h in pre_hooks if not h["success"]]
    if blocked:
        msg = "\n".join(f"  [hook] {h['command']}: {h['output']}" for h in blocked)
        return _complete_call(
            wire,
            call,
            _error_block(call.id, f"tool blocked by PreToolUse hook:\n{msg}"),
        )

    if call.name == "exit_plan_mode":
        plan_summary = str(call.arguments.get("plan_summary", ""))
        if not await approve_plan(state, plan_summary):
            if state.abort_event.is_set():
                return _complete_call(
                    wire,
                    call,
                    _error_block(call.id, "error: interrupted by user"),
                )
            obs = "Plan not approved. Revise the plan and call exit_plan_mode again"
            wire.send(Line(f"plan rejected: {obs}"))
            return _complete_call(wire, call, _error_block(call.id, obs), outcome="declined")

    edit_preview: EditPreview | None = None
    if call.name in ("file_write", "file_edit"):
        edit_preview, preflight_err = _edit_preflight(call, ctx)
        if preflight_err is not None:
            return _complete_call(wire, call, _error_block(call.id, preflight_err))

    if decision.behavior == "ask":
        block, declined = await _confirm_or_intercept_ask(call, edit_preview, state, wire)
        if state.abort_event.is_set():
            return _complete_call(
                wire,
                call,
                _error_block(call.id, "error: interrupted by user"),
            )
        if block is not None:
            return _complete_call(wire, call, block, outcome="declined" if declined else "")

    # A crash inside the tool is reported by execute_one_tool_call as an error result.
    result = await tools.run(call, ctx)
    is_aborted = state.abort_event.is_set()
    block = make_tool_result_block(
        result.tool_call_id,
        result.content,
        is_error=result.is_error or is_aborted,
    )
    _complete_call(wire, call, block)

    if not result.is_error and not is_aborted:
        try:
            post_hooks = await run_tool_hooks(
                "PostToolUse",
                call.name,
                call.arguments,
                ctx.cwd,
                tool_result=result.content,
                signal=state.abort_event,
            )
        except Exception as exc:
            # The tool already ran and its result is settled; a hook failure cannot undo it.
            wire.send(Line(f"hook: PostToolUse {call.name} warning: {exc}"))
            post_hooks = []
        for hook in post_hooks:
            status = "ok" if hook["success"] else f"warning: {hook['output']}"
            wire.send(Line(f"hook: PostToolUse {call.name} {status}"))
    return block


async def execute_one_tool_call(
    call: ToolCall,
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry,
    wire: Wire,
) -> dict[str, Any]:
    """Execute one tool call and return its settled ``tool_result`` block.

    Every failure comes back as an error block -- including a crash inside the tool
    or anywhere in this pipeline -- so one broken call cannot end the run or discard
    its siblings' results in a parallel batch. Cancellation and ``KeyboardInterrupt``
    still propagate.
    """
    try:
        return await _execute_tool_call(call, ctx, state, tools, wire)
    except Exception as exc:
        return _complete_call(wire, call, _exception_block(call.id, exc))


def fail_truncated_tool_calls(calls: list[ToolCall], wire: Wire) -> list[dict[str, Any]]:
    """Return an error result for every call in an output-truncated assistant message.

    A ``max_tokens`` stop means the argument text may have been cut mid-JSON. A
    truncated call can still parse and pass validation while missing arguments, so
    none of them are safe to run; the model is asked to re-issue them in full.
    """
    blocks: list[dict[str, Any]] = []
    for call in calls:
        wire.send(
            ToolCallStarted(
                call_id=call.id,
                name=call.name,
                args_preview=_format_args_preview(call.arguments),
                args_full=_format_args_full(call.arguments),
            )
        )
        blocks.append(
            _complete_call(
                wire,
                call,
                _error_block(
                    call.id,
                    f'Tool call "{call.name}" was not executed: the response hit the '
                    "output token limit, so its arguments may be truncated. "
                    "Re-issue the tool call with complete arguments.",
                ),
                outcome="skipped",
            )
        )
    return blocks


def partition_tool_calls(calls: list[ToolCall], tools: ToolRegistry) -> list[list[ToolCall]]:
    """Group consecutive read-only tool calls into parallel batches; isolate write/unknown calls."""
    batches: list[list[ToolCall]] = []
    current: list[ToolCall] = []
    for call in calls:
        tool = tools.get(call.name)
        if tool is not None and tool.is_read_only:
            current.append(call)
        else:
            if current:
                batches.append(current)
                current = []
            batches.append([call])
    if current:
        batches.append(current)
    return batches


async def execute_plan_boundary_calls(
    calls: list[ToolCall],
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry,
    wire: Wire,
) -> list[dict[str, Any]] | None:
    """In plan mode, run ``exit_plan_mode`` alone and mark sibling tool calls in the turn as skipped."""
    if state.permission_mode != "plan":
        return None
    exit_call = next((call for call in calls if call.name == "exit_plan_mode"), None)
    if exit_call is None:
        return None

    blocks: list[dict[str, Any]] = []
    for call in calls:
        if call is exit_call:
            blocks.append(await execute_one_tool_call(call, ctx, state, tools, wire))
            continue
        skipped_content = (
            "Skipped because exit_plan_mode is waiting for approval. "
            "Re-issue this tool after approval if needed."
        )
        blocks.append(
            _complete_call(
                wire,
                call,
                _error_block(call.id, skipped_content),
                outcome="skipped",
            )
        )
    return blocks
