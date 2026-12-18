"""Core tool protocol, execution pipeline, batch scheduling, and ``run_tool_call``."""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import time
from collections.abc import Awaitable, Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal

from ..context import TokenUsage
from ..fs_safety import ReadFileState, SkipPolicy
from ..llm import CancellationSignal, ToolCall, ToolResult
from ..llm.types import tool_result_message
from ..llm.validation import ToolArgumentError, validate_tool_arguments
from ..runtime import RuntimeState
from .events import (
    AgentEventSink,
    MessageEnd,
    MessageStart,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
)

ToolExecutionMode = Literal["sequential", "parallel"]
ToolUpdateCallback = Callable[[ToolResult | str], Awaitable[None] | None]

TOOL_ERROR_MAX_CHARS = 2000
_UNSET: Any = object()


@dataclass
class ToolContext:
    """Execution context passed to every tool invocation."""

    cwd: Path
    skip_policy: SkipPolicy = field(default_factory=SkipPolicy.default)
    read_state: ReadFileState = field(default_factory=ReadFileState)
    state: RuntimeState | None = None
    on_update: ToolUpdateCallback | None = None
    signal: CancellationSignal | None = None


ToolFunc = Callable[..., Awaitable[str | ToolResult]]


@dataclass
class Tool:
    """Metadata, schema, execution mode, and callable handler for a model-accessible tool."""

    name: str
    description: str
    run: ToolFunc
    parameters: dict[str, Any] = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {},
            "required": [],
        }
    )
    is_read_only: bool = False
    output_schema: dict[str, Any] | None = None
    execution_mode: ToolExecutionMode | None = None
    prepare_arguments: Callable[[Any], dict[str, Any]] | None = None
    label: str = ""
    plan_allowed: bool = False
    low_risk_write: bool = False
    requires_ask: bool = False
    always_ask: bool = False
    plan_boundary: bool = False
    permission_checker: Callable[[dict[str, Any], Path], Any] | None = None
    preflight: Callable[[dict[str, Any], ToolContext], tuple[Any, str | None]] | None = None
    confirm: Callable[..., Awaitable[tuple[ToolResult | None, str]]] | None = None
    intercept: Callable[..., Awaitable[ToolResult | None]] | None = None

    def __post_init__(self) -> None:
        if self.execution_mode is None:
            self.execution_mode = "parallel" if self.is_read_only else "sequential"
        if not self.label:
            self.label = self.name


ToolList = list[Tool]


class ToolRegistry:
    """Maps tool names to Tool definitions and dispatches tool calls."""

    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        """Register a tool by its name."""
        self._tools[tool.name] = tool

    def list(self) -> ToolList:
        """Return all registered tools in registration order."""
        return list(self._tools.values())

    def get(self, name: str) -> Tool | None:
        """Look up a tool by name, or return None if unregistered."""
        return self._tools.get(name)

    async def run(
        self,
        call: ToolCall,
        context: ToolContext,
        *,
        on_update: ToolUpdateCallback | None = None,
    ) -> ToolResult:
        """Execute ``call`` and return a ToolResult (returns an error result if unknown)."""
        tool = self._tools.get(call.name)
        if tool is None:
            return ToolResult(
                tool_call_id=call.id,
                content=f"unknown tool: {call.name}",
                is_error=True,
                details={},
            )
        return await _invoke_tool_handler(
            tool,
            call.id,
            call.arguments,
            context,
            context.signal,
            on_update or context.on_update,
        )


@dataclass
class BeforeToolCallContext:
    """Context passed to ``before_tool_call`` after schema validation."""

    assistant_message: dict[str, Any]
    tool_call: ToolCall
    args: dict[str, Any]
    context: Any


@dataclass
class BeforeToolCallResult:
    """Decision returned by ``before_tool_call``.

    Returning ``block=True`` prevents execution and produces an immediate tool result.
    """

    block: bool = False
    reason: str | None = None
    terminate: bool = False
    is_error: bool = True
    details: Any = None
    outcome: str = ""


@dataclass
class AfterToolCallContext:
    """Context passed to ``after_tool_call`` after tool execution settles."""

    assistant_message: dict[str, Any]
    tool_call: ToolCall
    args: dict[str, Any]
    result: ToolResult
    is_error: bool
    context: Any


@dataclass
class AfterToolCallResult:
    """Partial override returned by ``after_tool_call`` (field-by-field merge)."""

    content: str | None = None
    details: Any = _UNSET
    structured_content: Any = _UNSET
    is_error: bool | None = None
    usage: TokenUsage | None = _UNSET
    terminate: bool | None = None
    outcome: str | None = None


BeforeToolCallFn = Callable[
    [BeforeToolCallContext, CancellationSignal | None],
    Awaitable[BeforeToolCallResult | dict[str, Any] | None]
    | BeforeToolCallResult
    | dict[str, Any]
    | None,
]
AfterToolCallFn = Callable[
    [AfterToolCallContext, CancellationSignal | None],
    Awaitable[AfterToolCallResult | dict[str, Any] | None]
    | AfterToolCallResult
    | dict[str, Any]
    | None,
]


@dataclass
class AgentToolCallOutcome:
    """Final outcome of a single tool call after hooks have run."""

    tool_call: ToolCall
    result: ToolResult
    is_error: bool
    duration_ms: int | float | None = None


@dataclass
class RunToolCallOptions:
    """Configuration passed to ``run_tool_call``."""

    tools: ToolRegistry | Sequence[Tool]
    assistant_message: dict[str, Any] = field(
        default_factory=lambda: {"role": "assistant", "content": []}
    )
    context: Any = None
    tool_context: ToolContext | None = None
    before_tool_call: BeforeToolCallFn | None = None
    after_tool_call: AfterToolCallFn | None = None
    signal: CancellationSignal | None = None
    on_update: ToolUpdateCallback | None = None


@dataclass
class _PreparedToolCall:
    kind: Literal["prepared"]
    tool_call: ToolCall
    tool: Tool
    args: dict[str, Any]


@dataclass
class _ImmediateToolCallOutcome:
    kind: Literal["immediate"]
    result: ToolResult
    is_error: bool


@dataclass
class _ExecutedToolCallOutcome:
    result: ToolResult
    is_error: bool
    duration_ms: int | float


@dataclass
class ExecutedToolCallBatch:
    """Batch of finalized tool result messages and batch early-termination flag."""

    messages: list[dict[str, Any]]
    outcomes: list[AgentToolCallOutcome]
    terminate: bool


def format_exception_error(exc: BaseException) -> str:
    """Format an unhandled tool or pipeline exception into a bounded model-facing error string."""
    detail = str(exc).strip() or exc.__class__.__name__
    if len(detail) > TOOL_ERROR_MAX_CHARS:
        detail = (
            detail[:TOOL_ERROR_MAX_CHARS]
            + f"… ({len(detail) - TOOL_ERROR_MAX_CHARS} chars elided)"
        )
    return f"error: tool raised {exc.__class__.__name__}: {detail}"


def _error_tool_result(
    tool_call_id: str,
    message: str,
    *,
    is_error: bool = True,
    details: Any = None,
    terminate: bool = False,
    outcome: str = "",
    duration_ms: int | float | None = None,
) -> ToolResult:
    return ToolResult(
        tool_call_id=tool_call_id,
        content=message,
        is_error=is_error,
        details={} if details is None else details,
        terminate=terminate,
        outcome=outcome,
        duration_ms=duration_ms,
    )


def _lookup_tool(tools: ToolRegistry | Sequence[Tool], name: str) -> Tool | None:
    if isinstance(tools, ToolRegistry):
        return tools.get(name)
    for tool in tools:
        if tool.name == name:
            return tool
    return None


def _coerce_before_result(
    raw: BeforeToolCallResult | dict[str, Any] | None,
) -> BeforeToolCallResult | None:
    if raw is None or isinstance(raw, BeforeToolCallResult):
        return raw
    if isinstance(raw, dict):
        return BeforeToolCallResult(
            block=bool(raw.get("block", False)),
            reason=raw.get("reason"),
            terminate=bool(raw.get("terminate", False)),
            is_error=bool(raw.get("is_error", raw.get("isError", True))),
            details=raw.get("details"),
            outcome=str(raw.get("outcome", "")),
        )
    return None


def _coerce_after_result(
    raw: AfterToolCallResult | dict[str, Any] | None,
) -> AfterToolCallResult | None:
    if raw is None or isinstance(raw, AfterToolCallResult):
        return raw
    if isinstance(raw, dict):
        return AfterToolCallResult(
            content=raw.get("content"),
            details=raw.get("details", _UNSET),
            structured_content=raw.get(
                "structured_content", raw.get("structuredContent", _UNSET)
            ),
            is_error=raw.get("is_error", raw.get("isError")),
            usage=raw.get("usage", _UNSET),
            terminate=raw.get("terminate"),
            outcome=raw.get("outcome"),
        )
    return None


async def _call_hook(fn: Callable[..., Any], context_arg: Any, signal: CancellationSignal | None) -> Any:
    try:
        sig = inspect.signature(fn)
    except ValueError, TypeError:
        res = fn(context_arg, signal)
    else:
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if len(params) >= 2 or has_varargs:
            res = fn(context_arg, signal)
        else:
            res = fn(context_arg)
    if inspect.isawaitable(res):
        return await res
    return res


async def _invoke_tool_handler(
    tool: Tool,
    tool_call_id: str,
    args: dict[str, Any],
    context: ToolContext | None,
    signal: CancellationSignal | None,
    on_update: ToolUpdateCallback | None,
) -> ToolResult:
    active_ctx = context if context is not None else ToolContext(cwd=Path.cwd())
    call_ctx = replace(active_ctx, on_update=on_update, signal=signal)

    handler = tool.run
    accepts_on_update = False
    try:
        sig = inspect.signature(handler)
        pos_params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        if len(pos_params) >= 3 or "on_update" in sig.parameters:
            accepts_on_update = True
    except ValueError, TypeError:
        accepts_on_update = False

    if accepts_on_update:
        raw_out = await handler(args, call_ctx, on_update)
    else:
        raw_out = await handler(args, call_ctx)

    if isinstance(raw_out, ToolResult):
        return ToolResult(
            tool_call_id=tool_call_id,
            content=raw_out.content,
            is_error=raw_out.is_error,
            details={} if raw_out.details is None else raw_out.details,
            structured_content=raw_out.structured_content,
            usage=raw_out.usage,
            duration_ms=raw_out.duration_ms,
            terminate=raw_out.terminate,
            outcome=raw_out.outcome,
        )
    return ToolResult(
        tool_call_id=tool_call_id,
        content=str(raw_out),
        is_error=False,
        details={},
    )


async def prepare_tool_call(
    context: Any,
    assistant_message: dict[str, Any],
    tool_call: ToolCall,
    tools: ToolRegistry | Sequence[Tool],
    before_tool_call: BeforeToolCallFn | None = None,
    signal: CancellationSignal | None = None,
) -> _PreparedToolCall | _ImmediateToolCallOutcome:
    """Validate arguments before running ``before_tool_call``; return prepared call or immediate error."""
    if signal is not None and signal.is_set():
        return _ImmediateToolCallOutcome(
            kind="immediate",
            result=_error_tool_result(
                tool_call.id,
                "error: interrupted by user",
                outcome="skipped",
            ),
            is_error=True,
        )

    tool = _lookup_tool(tools, tool_call.name)
    if tool is None:
        return _ImmediateToolCallOutcome(
            kind="immediate",
            result=_error_tool_result(tool_call.id, f"unknown tool: {tool_call.name}"),
            is_error=True,
        )

    if tool_call.arguments_error:
        return _ImmediateToolCallOutcome(
            kind="immediate",
            result=_error_tool_result(
                tool_call.id,
                f'Invalid arguments for tool "{tool_call.name}": {tool_call.arguments_error}',
            ),
            is_error=True,
        )

    try:
        raw_args: Any = tool_call.arguments
        if tool.prepare_arguments is not None:
            raw_args = tool.prepare_arguments(raw_args)
        validate_tool_arguments(tool.name, tool.parameters, raw_args)
        validated_args: dict[str, Any] = dict(raw_args) if isinstance(raw_args, dict) else {}
    except ToolArgumentError as exc:
        return _ImmediateToolCallOutcome(
            kind="immediate",
            result=_error_tool_result(tool_call.id, str(exc)),
            is_error=True,
        )
    except Exception as exc:
        return _ImmediateToolCallOutcome(
            kind="immediate",
            result=_error_tool_result(tool_call.id, format_exception_error(exc)),
            is_error=True,
        )

    if before_tool_call is not None:
        try:
            raw_before = await _call_hook(
                before_tool_call,
                BeforeToolCallContext(
                    assistant_message=assistant_message,
                    tool_call=tool_call,
                    args=validated_args,
                    context=context,
                ),
                signal,
            )
            before_result = _coerce_before_result(raw_before)
        except Exception as exc:
            return _ImmediateToolCallOutcome(
                kind="immediate",
                result=_error_tool_result(tool_call.id, format_exception_error(exc)),
                is_error=True,
            )

        if signal is not None and signal.is_set():
            return _ImmediateToolCallOutcome(
                kind="immediate",
                result=_error_tool_result(
                    tool_call.id,
                    "error: interrupted by user",
                    outcome=before_result.outcome if before_result else "",
                ),
                is_error=True,
            )

        if before_result is not None and before_result.block:
            return _ImmediateToolCallOutcome(
                kind="immediate",
                result=_error_tool_result(
                    tool_call.id,
                    before_result.reason or "Tool execution was blocked",
                    is_error=before_result.is_error,
                    details=before_result.details,
                    terminate=before_result.terminate,
                    outcome=before_result.outcome,
                ),
                is_error=before_result.is_error,
            )

    return _PreparedToolCall(
        kind="prepared",
        tool_call=tool_call,
        tool=tool,
        args=validated_args,
    )


async def execute_prepared_tool_call(
    prepared: _PreparedToolCall,
    tool_context: ToolContext | None,
    signal: CancellationSignal | None,
    on_update: ToolUpdateCallback | None,
) -> _ExecutedToolCallOutcome:
    """Execute ``prepared.tool`` measuring ``duration_ms`` with a monotonic clock."""
    update_tasks: list[asyncio.Task[Any]] = []
    accepting_updates = True
    started_at = time.perf_counter()

    def _elapsed_ms() -> float:
        return round((time.perf_counter() - started_at) * 1000.0, 3)

    def _scoped_update(partial: ToolResult | str) -> None:
        if not accepting_updates or on_update is None:
            return
        normalized = (
            partial
            if isinstance(partial, ToolResult)
            else ToolResult(tool_call_id=prepared.tool_call.id, content=str(partial), details={})
        )
        maybe_coro = on_update(normalized)
        if inspect.isawaitable(maybe_coro):
            update_tasks.append(asyncio.ensure_future(maybe_coro))

    async def _settle_updates(*, propagate: bool) -> None:
        if not update_tasks:
            return
        pending_updates = list(update_tasks)
        results = await asyncio.gather(*pending_updates, return_exceptions=True)
        update_tasks.clear()
        if propagate:
            for item in results:
                if isinstance(item, Exception):
                    raise item

    try:
        result = await _invoke_tool_handler(
            prepared.tool,
            prepared.tool_call.id,
            prepared.args,
            tool_context,
            signal,
            _scoped_update,
        )
        duration_ms = _elapsed_ms()
        accepting_updates = False
        await _settle_updates(propagate=True)

        if (
            prepared.tool.output_schema is not None
            and result.structured_content is not None
            and not result.is_error
            and isinstance(result.structured_content, dict)
        ):
            validate_tool_arguments(
                f"{prepared.tool.name}.output",
                prepared.tool.output_schema,
                result.structured_content,
            )

        result.duration_ms = duration_ms
        return _ExecutedToolCallOutcome(
            result=result,
            is_error=bool(result.is_error),
            duration_ms=duration_ms,
        )
    except Exception as exc:
        duration_ms = _elapsed_ms()
        accepting_updates = False
        await _settle_updates(propagate=False)
        err_msg = str(exc) if isinstance(exc, ToolArgumentError) else format_exception_error(exc)
        return _ExecutedToolCallOutcome(
            result=_error_tool_result(
                prepared.tool_call.id,
                err_msg,
                duration_ms=duration_ms,
            ),
            is_error=True,
            duration_ms=duration_ms,
        )
    finally:
        accepting_updates = False
        if update_tasks:
            for task in update_tasks:
                if not task.done():
                    task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.gather(*update_tasks, return_exceptions=True)
            update_tasks.clear()


async def finalize_executed_tool_call(
    context: Any,
    assistant_message: dict[str, Any],
    prepared: _PreparedToolCall,
    executed: _ExecutedToolCallOutcome,
    after_tool_call: AfterToolCallFn | None = None,
    signal: CancellationSignal | None = None,
) -> AgentToolCallOutcome:
    """Apply ``after_tool_call`` overrides and return the finalized ``AgentToolCallOutcome``."""
    result = executed.result
    is_error = executed.is_error

    if after_tool_call is not None:
        try:
            raw_after = await _call_hook(
                after_tool_call,
                AfterToolCallContext(
                    assistant_message=assistant_message,
                    tool_call=prepared.tool_call,
                    args=prepared.args,
                    result=result,
                    is_error=is_error,
                    context=context,
                ),
                signal,
            )
            after_result = _coerce_after_result(raw_after)
            if after_result is not None:
                if after_result.structured_content is not _UNSET:
                    structured_content = after_result.structured_content
                elif after_result.content is not None:
                    structured_content = None
                else:
                    structured_content = result.structured_content

                is_error = (
                    after_result.is_error if after_result.is_error is not None else is_error
                )
                result = ToolResult(
                    tool_call_id=result.tool_call_id,
                    content=(
                        after_result.content
                        if after_result.content is not None
                        else result.content
                    ),
                    is_error=is_error,
                    details=(
                        after_result.details
                        if after_result.details is not _UNSET
                        else result.details
                    ),
                    structured_content=structured_content,
                    usage=(
                        after_result.usage
                        if after_result.usage is not _UNSET
                        else result.usage
                    ),
                    duration_ms=executed.duration_ms,
                    terminate=(
                        after_result.terminate
                        if after_result.terminate is not None
                        else result.terminate
                    ),
                    outcome=(
                        after_result.outcome
                        if after_result.outcome is not None
                        else result.outcome
                    ),
                )
        except Exception as exc:
            is_error = True
            result = _error_tool_result(
                prepared.tool_call.id,
                format_exception_error(exc),
                duration_ms=executed.duration_ms,
            )

    return AgentToolCallOutcome(
        tool_call=prepared.tool_call,
        result=result,
        is_error=is_error,
        duration_ms=executed.duration_ms,
    )


async def run_tool_call(
    tool_call: ToolCall,
    options: RunToolCallOptions | None = None,
    *,
    tools: ToolRegistry | Sequence[Tool] | None = None,
    assistant_message: dict[str, Any] | None = None,
    context: Any = None,
    tool_context: ToolContext | None = None,
    before_tool_call: BeforeToolCallFn | None = None,
    after_tool_call: AfterToolCallFn | None = None,
    signal: CancellationSignal | None = None,
    on_update: ToolUpdateCallback | None = None,
) -> AgentToolCallOutcome:
    """Run one tool call through preparation, validation, ``before_tool_call``, execution, and ``after_tool_call``.

    Never raises for tool failures: an aborted signal, unknown tools, validation errors,
    blocked calls, and thrown exceptions come back with ``is_error=True``.
    """
    opts = options or RunToolCallOptions(
        tools=tools or (),
        assistant_message=assistant_message or {"role": "assistant", "content": []},
        context=context,
        tool_context=tool_context,
        before_tool_call=before_tool_call,
        after_tool_call=after_tool_call,
        signal=signal,
        on_update=on_update,
    )
    preparation = await prepare_tool_call(
        opts.context,
        opts.assistant_message,
        tool_call,
        opts.tools,
        before_tool_call=opts.before_tool_call,
        signal=opts.signal,
    )
    if isinstance(preparation, _ImmediateToolCallOutcome):
        return AgentToolCallOutcome(
            tool_call=tool_call,
            result=preparation.result,
            is_error=preparation.is_error,
            duration_ms=None,
        )
    executed = await execute_prepared_tool_call(
        preparation,
        opts.tool_context,
        opts.signal,
        opts.on_update,
    )
    return await finalize_executed_tool_call(
        opts.context,
        opts.assistant_message,
        preparation,
        executed,
        after_tool_call=opts.after_tool_call,
        signal=opts.signal,
    )


def partition_tool_calls(
    calls: Sequence[ToolCall],
    tools: ToolRegistry | Sequence[Tool],
) -> list[list[ToolCall]]:
    """Group consecutive parallel-capable tool calls into batches; isolate sequential/unknown calls."""
    batches: list[list[ToolCall]] = []
    current: list[ToolCall] = []
    for call in calls:
        tool = _lookup_tool(tools, call.name)
        is_parallel = tool is not None and (
            tool.execution_mode == "parallel"
            or (tool.execution_mode is None and tool.is_read_only)
        )
        if is_parallel:
            current.append(call)
        else:
            if current:
                batches.append(current)
                current = []
            batches.append([call])
    if current:
        batches.append(current)
    return batches


def should_terminate_tool_batch(outcomes: Sequence[AgentToolCallOutcome]) -> bool:
    """Return True when a non-empty batch has ``terminate=True`` on every finalized tool result."""
    return len(outcomes) > 0 and all(outcome.result.terminate for outcome in outcomes)


def outcome_to_tool_result_message(outcome: AgentToolCallOutcome) -> dict[str, Any]:
    """Convert an ``AgentToolCallOutcome`` into a standalone ``ToolResultMessage``."""
    return tool_result_message(
        outcome.tool_call.id,
        outcome.result.content,
        tool_name=outcome.tool_call.name,
        is_error=outcome.is_error,
        details=outcome.result.details,
        structured_content=outcome.result.structured_content,
        usage=outcome.result.usage,
        duration_ms=outcome.duration_ms,
        outcome=outcome.result.outcome,
    )


async def _emit_event(emit: AgentEventSink | None, event: Any) -> None:
    if emit is None:
        return
    res = emit(event)
    if inspect.isawaitable(res):
        await res


async def fail_truncated_tool_call_batch(
    calls: Sequence[ToolCall],
    emit: AgentEventSink | None = None,
) -> ExecutedToolCallBatch:
    """Fail all tool calls from an output-truncated assistant message without running them."""
    messages: list[dict[str, Any]] = []
    outcomes: list[AgentToolCallOutcome] = []
    for call in calls:
        await _emit_event(
            emit,
            ToolExecutionStart(
                tool_call_id=call.id,
                tool_name=call.name,
                args=call.arguments,
            ),
        )
        err_result = _error_tool_result(
            call.id,
            f'Tool call "{call.name}" was not executed: the response hit the '
            "output token limit, so its arguments may be truncated. "
            "Re-issue the tool call with complete arguments.",
            outcome="skipped",
        )
        outcome = AgentToolCallOutcome(
            tool_call=call,
            result=err_result,
            is_error=True,
            duration_ms=None,
        )
        await _emit_event(
            emit,
            ToolExecutionEnd(
                tool_call_id=call.id,
                tool_name=call.name,
                result=err_result,
                is_error=True,
                duration_ms=None,
                outcome="skipped",
            ),
        )
        msg = outcome_to_tool_result_message(outcome)
        await _emit_event(emit, MessageStart(message=msg))
        await _emit_event(emit, MessageEnd(message=msg))
        outcomes.append(outcome)
        messages.append(msg)
    return ExecutedToolCallBatch(messages=messages, outcomes=outcomes, terminate=False)


async def execute_tool_call_batch(
    context: Any,
    assistant_message: dict[str, Any],
    calls: Sequence[ToolCall],
    tools: ToolRegistry | Sequence[Tool],
    *,
    tool_execution: ToolExecutionMode = "parallel",
    tool_context: ToolContext | None = None,
    before_tool_call: BeforeToolCallFn | None = None,
    after_tool_call: AfterToolCallFn | None = None,
    signal: CancellationSignal | None = None,
    emit: AgentEventSink | None = None,
) -> ExecutedToolCallBatch:
    """Execute tool calls from an assistant turn in sequential or partitioned parallel mode."""
    if tool_execution == "sequential":
        batches = [[call] for call in calls]
    else:
        batches = partition_tool_calls(calls, tools)

    all_outcomes: list[AgentToolCallOutcome] = []
    all_messages: list[dict[str, Any]] = []

    for batch in batches:
        if len(batch) == 1:
            call = batch[0]
            await _emit_event(
                emit,
                ToolExecutionStart(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    args=call.arguments,
                ),
            )
            outcome = await run_tool_call(
                call,
                tools=tools,
                assistant_message=assistant_message,
                context=context,
                tool_context=tool_context,
                before_tool_call=before_tool_call,
                after_tool_call=after_tool_call,
                signal=signal,
                on_update=lambda partial, c=call: _emit_event(
                    emit,
                    ToolExecutionUpdate(
                        tool_call_id=c.id,
                        tool_name=c.name,
                        args=c.arguments,
                        partial_result=partial,
                    ),
                ),
            )
            await _emit_event(
                emit,
                ToolExecutionEnd(
                    tool_call_id=call.id,
                    tool_name=call.name,
                    result=outcome.result,
                    is_error=outcome.is_error,
                    duration_ms=outcome.duration_ms,
                    outcome=outcome.result.outcome,
                ),
            )
            msg = outcome_to_tool_result_message(outcome)
            await _emit_event(emit, MessageStart(message=msg))
            await _emit_event(emit, MessageEnd(message=msg))
            all_outcomes.append(outcome)
            all_messages.append(msg)
        else:
            # Parallel batch: prepare sequentially in source order, then execute prepared calls concurrently.
            entries: list[
                AgentToolCallOutcome | Callable[[], Awaitable[AgentToolCallOutcome]]
            ] = []
            for call in batch:
                await _emit_event(
                    emit,
                    ToolExecutionStart(
                        tool_call_id=call.id,
                        tool_name=call.name,
                        args=call.arguments,
                    ),
                )
                prep = await prepare_tool_call(
                    context,
                    assistant_message,
                    call,
                    tools,
                    before_tool_call=before_tool_call,
                    signal=signal,
                )
                if isinstance(prep, _ImmediateToolCallOutcome):
                    immediate_outcome = AgentToolCallOutcome(
                        tool_call=call,
                        result=prep.result,
                        is_error=prep.is_error,
                        duration_ms=None,
                    )
                    await _emit_event(
                        emit,
                        ToolExecutionEnd(
                            tool_call_id=call.id,
                            tool_name=call.name,
                            result=immediate_outcome.result,
                            is_error=immediate_outcome.is_error,
                            duration_ms=None,
                            outcome=immediate_outcome.result.outcome,
                        ),
                    )
                    entries.append(immediate_outcome)
                    continue

                async def _run_prepared(
                    p: _PreparedToolCall = prep,
                    c: ToolCall = call,
                ) -> AgentToolCallOutcome:
                    if signal is not None and signal.is_set():
                        aborted_outcome = AgentToolCallOutcome(
                            tool_call=c,
                            result=_error_tool_result(
                                c.id,
                                "error: interrupted by user",
                                outcome="skipped",
                            ),
                            is_error=True,
                            duration_ms=None,
                        )
                        await _emit_event(
                            emit,
                            ToolExecutionEnd(
                                tool_call_id=c.id,
                                tool_name=c.name,
                                result=aborted_outcome.result,
                                is_error=True,
                                duration_ms=None,
                                outcome="skipped",
                            ),
                        )
                        return aborted_outcome

                    executed = await execute_prepared_tool_call(
                        p,
                        tool_context,
                        signal,
                        lambda partial, tc=c: _emit_event(
                            emit,
                            ToolExecutionUpdate(
                                tool_call_id=tc.id,
                                tool_name=tc.name,
                                args=tc.arguments,
                                partial_result=partial,
                            ),
                        ),
                    )
                    finalized = await finalize_executed_tool_call(
                        context,
                        assistant_message,
                        p,
                        executed,
                        after_tool_call=after_tool_call,
                        signal=signal,
                    )
                    await _emit_event(
                        emit,
                        ToolExecutionEnd(
                            tool_call_id=c.id,
                            tool_name=c.name,
                            result=finalized.result,
                            is_error=finalized.is_error,
                            duration_ms=finalized.duration_ms,
                            outcome=finalized.result.outcome,
                        ),
                    )
                    return finalized

                entries.append(_run_prepared)

            async def _resolve_entry(
                entry: AgentToolCallOutcome | Callable[[], Awaitable[AgentToolCallOutcome]],
            ) -> AgentToolCallOutcome:
                if isinstance(entry, AgentToolCallOutcome):
                    return entry
                return await entry()

            batch_outcomes = list(
                await asyncio.gather(*(_resolve_entry(entry) for entry in entries))
            )
            for outcome in batch_outcomes:
                msg = outcome_to_tool_result_message(outcome)
                await _emit_event(emit, MessageStart(message=msg))
                await _emit_event(emit, MessageEnd(message=msg))
                all_outcomes.append(outcome)
                all_messages.append(msg)

    return ExecutedToolCallBatch(
        messages=all_messages,
        outcomes=all_outcomes,
        terminate=should_terminate_tool_batch(all_outcomes),
    )
