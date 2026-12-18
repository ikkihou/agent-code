"""Core turn and tool scheduling loop decoupled from product policy."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator, Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from ..llm import (
    CancellationSignal,
    ModelRequestAborted,
    ModelResponse,
    ModelStreamEvent,
    ToolCall,
)
from ..llm.types import (
    assistant_message,
    calls_from_blocks,
    default_convert_to_llm,
    make_text_block,
    make_tool_use_block,
    set_provenance,
    tool_use_blocks,
)
from .events import (
    AgentEnd,
    AgentEventSink,
    AgentStart,
    MessageEnd,
    MessageStart,
    MessageUpdate,
    TurnEnd,
    TurnStart,
)
from .tools import (
    AfterToolCallFn,
    BeforeToolCallFn,
    Tool,
    ToolContext,
    ToolExecutionMode,
    ToolRegistry,
    execute_tool_call_batch,
    fail_truncated_tool_call_batch,
)


@dataclass
class AgentContext:
    """Conversation transcript, executable tools, and system prompt for an agent run."""

    messages: list[dict[str, Any]]
    tools: ToolRegistry | Sequence[Tool] = field(default_factory=list)
    system_prompt: str | None = None


@dataclass
class AgentTurnContext:
    """Snapshot passed to ``finish_turn`` and ``prepare_next_turn`` after a turn completes."""

    message: dict[str, Any]
    tool_results: list[dict[str, Any]]
    context: AgentContext
    new_messages: list[dict[str, Any]]
    response: ModelResponse | None = None
    streamed_parts: list[str] = field(default_factory=list)
    step_count: int = 0
    aborted: bool = False


@dataclass
class AgentTurnDecision:
    """Decision returned by ``finish_turn``.

    - ``action="continue"``: guarantees at least one more provider request (and optionally
      injects ``messages`` before that request).
    - ``action="end"``: terminates the loop immediately without polling queues (and optionally
      appends ``messages`` before exiting).
    """

    action: Literal["continue", "end"]
    messages: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class PrepareRequestContext:
    """State available to ``prepare_request`` immediately before a provider call."""

    context: AgentContext
    model: str = ""
    provider: str = ""


@dataclass
class AgentRequestUpdate:
    """Replacement request state returned by ``prepare_request``."""

    context: AgentContext | None = None
    model: str | None = None
    provider: str | None = None


@dataclass
class AgentLoopTurnUpdate:
    """Replacement runtime state returned by ``prepare_next_turn``."""

    context: AgentContext | None = None
    messages: list[dict[str, Any]] = field(default_factory=list)
    model: str | None = None
    provider: str | None = None


FinishTurnFn = Callable[
    [AgentTurnContext, CancellationSignal | None],
    Awaitable[AgentTurnDecision | dict[str, Any] | None]
    | AgentTurnDecision
    | dict[str, Any]
    | None,
]
PrepareRequestFn = Callable[
    [PrepareRequestContext, CancellationSignal | None],
    Awaitable[AgentRequestUpdate | dict[str, Any] | None]
    | AgentRequestUpdate
    | dict[str, Any]
    | None,
]
PrepareNextTurnFn = Callable[
    [AgentTurnContext],
    Awaitable[AgentLoopTurnUpdate | dict[str, Any] | None]
    | AgentLoopTurnUpdate
    | dict[str, Any]
    | None,
]
StreamFn = Callable[
    [list[dict[str, Any]], list[Tool], str | None, CancellationSignal | None],
    AsyncIterator[ModelStreamEvent],
]


@dataclass
class AgentLoopConfig:
    """Configuration and lifecycle hooks for ``run_agent_loop``."""

    model: str = ""
    provider: str = ""
    max_steps: int | None = None
    tool_execution: ToolExecutionMode = "parallel"
    tool_context: ToolContext | None = None
    convert_to_llm: Callable[
        [Sequence[Mapping[str, Any]]],
        list[dict[str, Any]] | Awaitable[list[dict[str, Any]]],
    ] = default_convert_to_llm
    transform_context: (
        Callable[
            [list[dict[str, Any]], CancellationSignal | None],
            list[dict[str, Any]] | Awaitable[list[dict[str, Any]]],
        ]
        | None
    ) = None
    prepare_request: PrepareRequestFn | None = None
    prepare_next_turn: PrepareNextTurnFn | None = None
    finish_turn: FinishTurnFn | None = None
    before_tool_call: BeforeToolCallFn | None = None
    after_tool_call: AfterToolCallFn | None = None
    get_steering_messages: (
        Callable[[], list[dict[str, Any]] | Awaitable[list[dict[str, Any]]]] | None
    ) = None
    get_follow_up_messages: (
        Callable[[], list[dict[str, Any]] | Awaitable[list[dict[str, Any]]]] | None
    ) = None
    on_truncated_tool_calls: Callable[[list[ToolCall]], Awaitable[None] | None] | None = None


def build_assistant_message(
    response: ModelResponse,
    provider: str = "",
    model: str = "",
) -> dict[str, Any]:
    """Convert a ``ModelResponse`` into a canonical ``AssistantMessage`` dict."""
    if response.assistant_content:
        message = assistant_message(response.assistant_content)
    else:
        content: list[dict[str, Any]] = []
        if response.text:
            content.append(make_text_block(response.text))
        for call in response.tool_calls or []:
            content.append(make_tool_use_block(call))
        message = assistant_message(content)
    set_provenance(message, provider, model)
    return message


def _tools_list(tools: ToolRegistry | Sequence[Tool]) -> list[Tool]:
    if isinstance(tools, ToolRegistry):
        return tools.list()
    return list(tools)


async def _emit(emit: AgentEventSink | None, event: Any) -> None:
    if emit is None:
        return
    res = emit(event)
    if inspect.isawaitable(res):
        await res


async def _call_maybe_async(fn: Callable[..., Any], *args: Any) -> Any:
    res = fn(*args)
    if inspect.isawaitable(res):
        return await res
    return res


async def _call_with_optional_signal(
    fn: Callable[..., Any],
    arg: Any,
    signal: CancellationSignal | None,
) -> Any:
    try:
        sig = inspect.signature(fn)
    except ValueError, TypeError:
        res = fn(arg, signal)
    else:
        params = [
            p
            for p in sig.parameters.values()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
        if len(params) >= 2 or has_varargs:
            res = fn(arg, signal)
        else:
            res = fn(arg)
    if inspect.isawaitable(res):
        return await res
    return res


def _coerce_turn_decision(
    raw: AgentTurnDecision | dict[str, Any] | None,
) -> AgentTurnDecision | None:
    if raw is None or isinstance(raw, AgentTurnDecision):
        return raw
    if isinstance(raw, dict) and raw.get("action") in ("continue", "end"):
        action: Literal["continue", "end"] = (
            "continue" if raw["action"] == "continue" else "end"
        )
        return AgentTurnDecision(
            action=action,
            messages=list(raw.get("messages") or []),
        )
    return None


def _coerce_request_update(
    raw: AgentRequestUpdate | dict[str, Any] | None,
) -> AgentRequestUpdate | None:
    if raw is None or isinstance(raw, AgentRequestUpdate):
        return raw
    if isinstance(raw, dict):
        return AgentRequestUpdate(
            context=raw.get("context"),
            model=raw.get("model"),
            provider=raw.get("provider"),
        )
    return None


def _coerce_turn_update(
    raw: AgentLoopTurnUpdate | dict[str, Any] | None,
) -> AgentLoopTurnUpdate | None:
    if raw is None or isinstance(raw, AgentLoopTurnUpdate):
        return raw
    if isinstance(raw, dict):
        return AgentLoopTurnUpdate(
            context=raw.get("context"),
            messages=list(raw.get("messages") or []),
            model=raw.get("model"),
            provider=raw.get("provider"),
        )
    return None


async def run_agent_loop(
    prompts: Sequence[dict[str, Any]],
    context: AgentContext,
    config: AgentLoopConfig,
    emit: AgentEventSink | None = None,
    signal: CancellationSignal | None = None,
    stream_fn: StreamFn | None = None,
) -> list[dict[str, Any]]:
    """Start an agent loop with new prompt messages added to ``context``."""
    if stream_fn is None:
        raise ValueError("run_agent_loop requires a stream_fn")

    initial_messages = [dict(m) for m in prompts]
    new_messages: list[dict[str, Any]] = list(initial_messages)
    current_context = AgentContext(
        messages=[*context.messages, *initial_messages],
        tools=context.tools,
        system_prompt=context.system_prompt,
    )

    await _emit(emit, AgentStart())
    await _emit(emit, TurnStart())
    for message in initial_messages:
        await _emit(emit, MessageStart(message=message))
        await _emit(emit, MessageEnd(message=message))

    await _run_loop(current_context, new_messages, config, signal, emit, stream_fn)
    context.messages = current_context.messages
    return new_messages


async def run_agent_loop_continue(
    context: AgentContext,
    config: AgentLoopConfig,
    emit: AgentEventSink | None = None,
    signal: CancellationSignal | None = None,
    stream_fn: StreamFn | None = None,
) -> list[dict[str, Any]]:
    """Continue an agent loop from existing ``context`` without adding a new prompt message."""
    if stream_fn is None:
        raise ValueError("run_agent_loop_continue requires a stream_fn")
    if not context.messages:
        raise ValueError("Cannot continue: no messages in context")
    if context.messages[-1].get("role") == "assistant":
        raise ValueError("Cannot continue from message role: assistant")

    new_messages: list[dict[str, Any]] = []
    current_context = AgentContext(
        messages=list(context.messages),
        tools=context.tools,
        system_prompt=context.system_prompt,
    )

    await _emit(emit, AgentStart())
    await _emit(emit, TurnStart())

    await _run_loop(current_context, new_messages, config, signal, emit, stream_fn)
    context.messages = current_context.messages
    return new_messages


async def _stream_assistant_step(
    context: AgentContext,
    config: AgentLoopConfig,
    signal: CancellationSignal | None,
    emit: AgentEventSink | None,
    stream_fn: StreamFn,
) -> tuple[dict[str, Any], ModelResponse | None, list[str], bool]:
    """Transform and convert messages, consume ``stream_fn``, and emit message lifecycle events."""
    messages = context.messages
    if config.transform_context is not None:
        messages = await _call_with_optional_signal(config.transform_context, messages, signal)

    llm_messages = await _call_maybe_async(config.convert_to_llm, messages)

    response: ModelResponse | None = None
    streamed_parts: list[str] = []
    started = False
    partial_msg: dict[str, Any] = {"role": "assistant", "content": ""}

    try:
        async for event in stream_fn(
            llm_messages,
            _tools_list(context.tools),
            context.system_prompt,
            signal,
        ):
            if event.type == "text_delta" and event.text:
                if not started:
                    started = True
                    await _emit(emit, MessageStart(message=dict(partial_msg)))
                streamed_parts.append(event.text)
                partial_msg["content"] = "".join(streamed_parts)
                await _emit(
                    emit,
                    MessageUpdate(
                        message=dict(partial_msg),
                        delta_type="text_delta",
                        delta=event.text,
                    ),
                )
            elif event.type == "thinking_delta" and event.text:
                if not started:
                    started = True
                    await _emit(emit, MessageStart(message=dict(partial_msg)))
                await _emit(
                    emit,
                    MessageUpdate(
                        message=dict(partial_msg),
                        delta_type="thinking_delta",
                        delta=event.text,
                    ),
                )
            elif event.type == "completed":
                response = event.response
    except ModelRequestAborted:
        aborted_msg: dict[str, Any] = {
            "role": "assistant",
            "content": [],
            "stop_reason": "aborted",
        }
        return aborted_msg, None, streamed_parts, True

    if signal is not None and signal.is_set():
        aborted_msg = {
            "role": "assistant",
            "content": [],
            "stop_reason": "aborted",
        }
        return aborted_msg, response, streamed_parts, True

    if response is None:
        raise RuntimeError("provider stream ended without a completed response")

    final_msg: dict[str, Any] = dict(
        build_assistant_message(response, config.provider, config.model)
    )
    if response.stop_reason in ("aborted", "error"):
        final_msg["stop_reason"] = response.stop_reason

    if not started:
        await _emit(emit, MessageStart(message=dict(final_msg)))
    await _emit(emit, MessageEnd(message=final_msg))
    return final_msg, response, streamed_parts, False


async def _run_loop(
    initial_context: AgentContext,
    new_messages: list[dict[str, Any]],
    config: AgentLoopConfig,
    signal: CancellationSignal | None,
    emit: AgentEventSink | None,
    stream_fn: StreamFn,
) -> None:
    """Main turn/tool scheduling loop shared by ``run_agent_loop`` and ``run_agent_loop_continue``."""
    current_context = initial_context
    last_completed_turn: AgentTurnContext | None = None
    explicit_continuation = False
    step_limit = config.max_steps if config.max_steps is not None and config.max_steps > 0 else None
    step_count = 0

    pending_messages: list[dict[str, Any]] = (
        list(await _call_maybe_async(config.get_steering_messages) or [])
        if config.get_steering_messages is not None
        else []
    )

    while True:
        has_more_tool_calls = True

        while has_more_tool_calls or len(pending_messages) > 0:
            if step_limit is not None and step_count >= step_limit:
                await _emit(emit, AgentEnd(messages=new_messages))
                return

            prepared_messages: list[dict[str, Any]] = []
            if last_completed_turn is not None:
                if config.prepare_next_turn is not None:
                    raw_turn_update = await _call_maybe_async(
                        config.prepare_next_turn, last_completed_turn
                    )
                    turn_update = _coerce_turn_update(raw_turn_update)
                    if turn_update is not None:
                        if turn_update.context is not None:
                            current_context.messages = list(turn_update.context.messages)
                            current_context.tools = turn_update.context.tools
                            current_context.system_prompt = turn_update.context.system_prompt
                        prepared_messages = list(turn_update.messages)
                        if turn_update.model is not None:
                            config.model = turn_update.model
                        if turn_update.provider is not None:
                            config.provider = turn_update.provider
                if not pending_messages and config.get_steering_messages is not None:
                    pending_messages = list(
                        await _call_maybe_async(config.get_steering_messages) or []
                    )
                await _emit(emit, TurnStart())

            for message in [*prepared_messages, *pending_messages]:
                msg_copy = dict(message)
                await _emit(emit, MessageStart(message=msg_copy))
                await _emit(emit, MessageEnd(message=msg_copy))
                current_context.messages.append(msg_copy)
                new_messages.append(msg_copy)
            pending_messages = []

            if signal is not None and signal.is_set():
                aborted_msg: dict[str, Any] = {
                    "role": "assistant",
                    "content": [],
                    "stop_reason": "aborted",
                }
                last_completed_turn = AgentTurnContext(
                    message=aborted_msg,
                    tool_results=[],
                    context=current_context,
                    new_messages=new_messages,
                    response=None,
                    streamed_parts=[],
                    step_count=step_count,
                    aborted=True,
                )
                if config.finish_turn is not None:
                    await _call_with_optional_signal(
                        config.finish_turn, last_completed_turn, signal
                    )
                await _emit(emit, TurnEnd(message=aborted_msg, tool_results=[]))
                await _emit(emit, AgentEnd(messages=new_messages))
                return

            step_count += 1

            if config.prepare_request is not None:
                raw_req_update = await _call_with_optional_signal(
                    config.prepare_request,
                    PrepareRequestContext(
                        context=current_context,
                        model=config.model,
                        provider=config.provider,
                    ),
                    signal,
                )
                req_update = _coerce_request_update(raw_req_update)
                if req_update is not None:
                    if req_update.context is not None:
                        current_context.messages = list(req_update.context.messages)
                        current_context.tools = req_update.context.tools
                        current_context.system_prompt = req_update.context.system_prompt
                    if req_update.model is not None:
                        config.model = req_update.model
                    if req_update.provider is not None:
                        config.provider = req_update.provider

            assistant_msg, response, streamed_parts, aborted_by_signal = (
                await _stream_assistant_step(
                    current_context,
                    config,
                    signal,
                    emit,
                    stream_fn,
                )
            )

            if aborted_by_signal:
                last_completed_turn = AgentTurnContext(
                    message=assistant_msg,
                    tool_results=[],
                    context=current_context,
                    new_messages=new_messages,
                    response=response,
                    streamed_parts=streamed_parts,
                    step_count=step_count,
                    aborted=True,
                )
                if config.finish_turn is not None:
                    await _call_with_optional_signal(
                        config.finish_turn, last_completed_turn, signal
                    )
                await _emit(emit, TurnEnd(message=assistant_msg, tool_results=[]))
                await _emit(emit, AgentEnd(messages=new_messages))
                return

            current_context.messages.append(assistant_msg)
            new_messages.append(assistant_msg)

            if assistant_msg.get("stop_reason") in ("aborted", "error"):
                last_completed_turn = AgentTurnContext(
                    message=assistant_msg,
                    tool_results=[],
                    context=current_context,
                    new_messages=new_messages,
                    response=response,
                    streamed_parts=streamed_parts,
                    step_count=step_count,
                    aborted=assistant_msg.get("stop_reason") == "aborted",
                )
                if config.finish_turn is not None:
                    await _call_with_optional_signal(
                        config.finish_turn, last_completed_turn, signal
                    )
                await _emit(emit, TurnEnd(message=assistant_msg, tool_results=[]))
                await _emit(emit, AgentEnd(messages=new_messages))
                return

            tool_calls = (
                list(response.tool_calls)
                if response is not None and response.tool_calls
                else calls_from_blocks(tool_use_blocks(assistant_msg))
            )

            tool_results: list[dict[str, Any]] = []
            has_more_tool_calls = False
            if tool_calls:
                stop_reason = (
                    response.stop_reason
                    if response is not None
                    else str(assistant_msg.get("stop_reason", ""))
                )
                if stop_reason in ("max_tokens", "length"):
                    if config.on_truncated_tool_calls is not None:
                        await _call_maybe_async(config.on_truncated_tool_calls, tool_calls)
                    batch = await fail_truncated_tool_call_batch(tool_calls, emit=emit)
                else:
                    batch = await execute_tool_call_batch(
                        current_context,
                        assistant_msg,
                        tool_calls,
                        current_context.tools,
                        tool_execution=config.tool_execution,
                        tool_context=config.tool_context,
                        before_tool_call=config.before_tool_call,
                        after_tool_call=config.after_tool_call,
                        signal=signal,
                        emit=emit,
                    )
                tool_results.extend(batch.messages)
                has_more_tool_calls = not batch.terminate
                for result_msg in tool_results:
                    current_context.messages.append(dict(result_msg))
                    new_messages.append(dict(result_msg))

            last_completed_turn = AgentTurnContext(
                message=assistant_msg,
                tool_results=tool_results,
                context=current_context,
                new_messages=new_messages,
                response=response,
                streamed_parts=streamed_parts,
                step_count=step_count,
                aborted=False,
            )
            decision: AgentTurnDecision | None = None
            if config.finish_turn is not None:
                raw_decision = await _call_with_optional_signal(
                    config.finish_turn, last_completed_turn, signal
                )
                decision = _coerce_turn_decision(raw_decision)

            if decision is not None and decision.action == "end" and decision.messages:
                for msg in decision.messages:
                    msg_copy = dict(msg)
                    await _emit(emit, MessageStart(message=msg_copy))
                    await _emit(emit, MessageEnd(message=msg_copy))
                    current_context.messages.append(msg_copy)
                    new_messages.append(msg_copy)

            await _emit(emit, TurnEnd(message=assistant_msg, tool_results=tool_results))

            if decision is not None and decision.action == "end":
                await _emit(emit, AgentEnd(messages=new_messages))
                return

            explicit_continuation = decision is not None and decision.action == "continue"
            steered: list[dict[str, Any]] = []
            if config.get_steering_messages is not None and not (
                signal is not None and signal.is_set()
            ):
                steered = list(await _call_maybe_async(config.get_steering_messages) or [])
            decision_msgs = list(decision.messages) if decision is not None else []
            pending_messages = [*decision_msgs, *steered]
            if has_more_tool_calls or len(pending_messages) > 0:
                explicit_continuation = False

        if step_limit is not None and step_count >= step_limit:
            break

        follow_up_messages: list[dict[str, Any]] = (
            list(await _call_maybe_async(config.get_follow_up_messages) or [])
            if config.get_follow_up_messages is not None
            else []
        )
        if follow_up_messages:
            explicit_continuation = False
            pending_messages = follow_up_messages
            continue

        if explicit_continuation:
            explicit_continuation = False
            continue

        break

    await _emit(emit, AgentEnd(messages=new_messages))
