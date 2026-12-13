"""Product agent composition layer: provider, session, compaction, system prompt, and policy hooks."""

from __future__ import annotations

import json
import time
from collections.abc import AsyncIterator
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from .compaction import compact_to_budget
from .context import (
    ContextBudget,
    estimate_message_tokens,
    estimate_messages_tokens,
    resolve_window,
)
from .core.events import (
    AgentEvent,
    MessageEnd,
    MessageUpdate,
    ToolExecutionEnd,
    ToolExecutionStart,
)
from .core.loop import (
    AgentContext,
    AgentLoopConfig,
    AgentRequestUpdate,
    AgentTurnContext,
    AgentTurnDecision,
    PrepareRequestContext,
    build_assistant_message,
    run_agent_loop,
)
from .fs_safety import SkipPolicy, load_gitignore
from .hooks import run_event_hooks
from .llm import (
    CancellationSignal,
    ModelProvider,
    ModelResponse,
    ModelStreamEvent,
    ToolCall,
    ToolResult,
)
from .llm.transform import _ANTHROPIC_CONSTRAINTS, ProtocolConstraints, transform_messages
from .llm.types import (
    convert_to_llm,
    custom_message,
    text_from_message,
    user_message,
)
from .memory import load_agent_md
from .memory import load_index as load_memory_index
from .runtime import RuntimeState
from .session import Session
from .tool_execution import (
    approve_plan,
    format_args_full,
    format_args_preview,
    make_product_tool_hooks,
    run_post_tool_hooks,
)
from .tools import Tool, ToolContext, ToolRegistry
from .wire import (
    ContextCompacted,
    Line,
    PromptEcho,
    TextDelta,
    ThinkingDelta,
    ToolCallCompleted,
    ToolCallStarted,
    Wire,
)

_MAX_CONTINUATIONS = 2
_REPEAT_TOOL_WARN_THRESHOLD = 3
_REPEAT_TOOL_STOP_THRESHOLD = 4

_SYSTEM_CORE = (
    "You are an AI coding agent running inside a CLI harness. "
    "You have access to tools for reading/writing files, running shell commands, "
    "searching the web, and asking the user questions. "
    "Use tools when needed; respond directly when you can."
)


@dataclass
class AgentResult:
    """Final text, diagnostic trace, and conversation history produced by an agent turn."""

    final: str
    trace: list[str]
    messages: list[dict[str, Any]]


def build_system_prompt(cwd: Path) -> str:
    """Assemble the system prompt from core guidance, ``AGENT.md``, and ``MEMORY.md``."""
    parts: list[str] = [_SYSTEM_CORE]
    agent_md = load_agent_md(cwd)
    if agent_md:
        parts.append(agent_md)

    memory_idx = load_memory_index(cwd)
    if memory_idx:
        parts.append(f"<project-memory>\n{memory_idx}\n</project-memory>")

    return "\n\n".join(parts)


def _build_assistant_message(
    response: ModelResponse,
    provider: str = "",
    model: str = "",
) -> dict[str, Any]:
    """Convert a ModelResponse into a canonical assistant message dict."""
    return dict(build_assistant_message(response, provider, model))


def _emit_line(text: str, wire: Wire, trace: list[str]) -> None:
    """Record ``text`` in ``trace`` and send a ``Line`` notification over ``wire``."""
    trace.append(text)
    wire.send(Line(text))


def _interrupted_result(
    messages: list[dict[str, Any]],
    wire: Wire,
    trace: list[str],
) -> AgentResult:
    """Emit an interruption notice and return an interrupted AgentResult."""
    _emit_line("interrupted by user", wire, trace)
    return AgentResult(final="interrupted", trace=trace, messages=messages)


def _maybe_compact_history(
    messages: list[dict[str, Any]],
    budget: ContextBudget,
    wire: Wire,
    trace: list[str],
) -> list[dict[str, Any]]:
    """Compact ``messages`` when ``budget.should_compact()`` is True and a safe cut exists."""
    if not budget.should_compact():
        return messages

    before_ratio = budget.usage_ratio
    compacted = compact_to_budget(
        messages,
        budget.target_tokens(),
        max(1, budget.target_tokens() // 2),
    )
    if compacted is None:
        _emit_line("context compaction skipped: no safe boundary", wire, trace)
        return messages

    summarized = len(messages) - len(compacted) + 1
    after_ratio = estimate_messages_tokens(compacted) / budget.window_tokens
    budget.record_compaction(before_ratio, after_ratio, summarized)
    event = ContextCompacted(
        before_ratio=before_ratio,
        after_ratio=after_ratio,
        summarized_messages=summarized,
    )
    trace.append(event.describe())
    wire.send(event)
    return compacted


async def _provider_stream_fn(
    provider: ModelProvider,
    messages: list[dict[str, Any]],
    tools: list[Tool],
    system_prompt: str | None,
    signal: CancellationSignal | None = None,
) -> AsyncIterator[ModelStreamEvent]:
    """Transform canonical LLM messages for ``provider`` and stream completion events."""
    constraints = getattr(provider, "constraints", None) or _ANTHROPIC_CONSTRAINTS
    assert isinstance(constraints, ProtocolConstraints)
    outbound = transform_messages(messages, constraints)
    async for event in provider.complete_stream(
        outbound,
        tools,
        system_prompt,
        signal=signal,
    ):
        yield event


async def _find_continuation_prompt(
    response: ModelResponse | None,
    final_text: str,
    continuation_count: int,
    cwd: Path,
    *,
    signal: CancellationSignal | None = None,
) -> tuple[str, str] | None:
    """Return ``(reason, user_prompt)`` when the turn should auto-continue, or None."""
    if continuation_count >= _MAX_CONTINUATIONS:
        return None
    if signal is not None and signal.is_set():
        return None

    if response is not None and response.stop_reason == "max_tokens":
        return (
            "max_tokens reached — asking the model to continue",
            (
                "Your previous message was cut off (max_tokens reached). "
                "Continue from where you left off exactly; do not repeat "
                "anything you already wrote."
            ),
        )

    if not final_text.strip():
        return (
            "empty response — asking the model to retry",
            (
                "Your previous message was empty (no text and no tool calls). "
                "Reply with your actual answer or the next tool call."
            ),
        )

    payload = {
        "event": "Stop",
        "final_text": final_text,
        "cwd": str(cwd),
        "continuation_count": continuation_count,
    }
    for hook in await run_event_hooks("Stop", payload, cwd, signal=signal):
        if signal is not None and signal.is_set():
            return None
        if not hook["success"] and hook["output"].strip():
            forced = hook["output"].strip()
            return forced, f"continue: {forced}"

    return None


def _canonical_tool_args(arguments: dict[str, Any]) -> str:
    """Serialize tool arguments deterministically for repeat-call detection."""
    try:
        return json.dumps(arguments, sort_keys=True, ensure_ascii=False, default=str)
    except TypeError, ValueError:
        return str(arguments)


def _tool_calls_signature(tool_calls: list[ToolCall]) -> tuple[tuple[str, str], ...]:
    """Return a hashable signature for a batch of tool calls."""
    return tuple((call.name, _canonical_tool_args(call.arguments)) for call in tool_calls)


async def run_agent(
    prompt: str,
    provider: ModelProvider,
    tools: ToolRegistry,
    state: RuntimeState,
    max_steps: int | None = None,
    cwd: Path | None = None,
    session: Session | None = None,
    system_prompt: str | None = None,
    wire: Wire | None = None,
    budget: ContextBudget | None = None,
) -> AgentResult:
    """Assemble product hooks and run the core agent loop for a single user prompt."""
    resolved_cwd = cwd or Path.cwd()
    if budget is None:
        budget = state.context_budget or ContextBudget(resolve_window(state.provider))
    state.context_budget = budget

    ctx = ToolContext(
        cwd=resolved_cwd,
        skip_policy=SkipPolicy.default(gitignore=load_gitignore(resolved_cwd)),
        state=state,
    )
    prior_history = list(session.history) if session and session.history else []
    initial_user_msg = dict(user_message(prompt))
    if session is not None:
        session.append_messages([initial_user_msg])
    budget.reset(estimate_messages_tokens([*prior_history, initial_user_msg]))

    active_wire = wire if wire is not None else Wire()
    trace: list[str] = []
    continuation_count = 0
    step_limit = max_steps if max_steps is not None and max_steps > 0 else None
    last_tool_signature: tuple[tuple[str, str], ...] | None = None
    repeat_tool_count = 0
    interrupted = False
    completed_normally = False
    stopped_by_repeat = False
    final_answer = ""
    requests_made = 0
    initial_prompt_emitted = False
    started_tool_args: dict[str, dict[str, Any]] = {}

    before_tool_call, after_tool_call = make_product_tool_hooks(
        ctx, state, tools, active_wire
    )

    def prepare_request(
        req: PrepareRequestContext,
        _signal: CancellationSignal | None = None,
    ) -> AgentRequestUpdate:
        nonlocal requests_made
        requests_made += 1
        compacted = _maybe_compact_history(
            req.context.messages,
            budget,
            active_wire,
            trace,
        )
        return AgentRequestUpdate(
            context=replace(req.context, messages=compacted),
        )

    def on_truncated_tool_calls(calls: list[ToolCall]) -> None:
        _emit_line(
            f"max_tokens reached — refusing {len(calls)} "
            "possibly truncated tool call(s)",
            active_wire,
            trace,
        )

    def get_steering_messages() -> list[dict[str, Any]]:
        nonlocal continuation_count, last_tool_signature, repeat_tool_count
        if state.abort_event.is_set():
            return []
        steered = state.drain_steer()
        if not steered:
            return []
        continuation_count = 0
        last_tool_signature = None
        repeat_tool_count = 0
        steer_prompts: list[str] = []
        for item in steered:
            trace.append(f"steer: {item.prompt}")
            active_wire.send(PromptEcho(item.display))
            steer_prompts.append(item.prompt)
        return [dict(user_message("\n\n".join(steer_prompts)))]

    async def finish_turn(
        turn: AgentTurnContext,
        signal: CancellationSignal | None = None,
    ) -> AgentTurnDecision | None:
        nonlocal continuation_count, last_tool_signature, repeat_tool_count
        nonlocal interrupted, completed_normally, stopped_by_repeat, final_answer

        if turn.aborted or (signal is not None and signal.is_set()):
            interrupted = True
            return AgentTurnDecision(action="end")

        response = turn.response
        if response is not None:
            budget.observe(response.usage)
            if response.usage is None:
                budget.add_estimate(estimate_message_tokens(turn.message))
        for tr in turn.tool_results:
            budget.add_estimate(estimate_message_tokens(tr))

        tool_calls = list(response.tool_calls) if response and response.tool_calls else []
        if tool_calls or turn.tool_results:
            current_sig = _tool_calls_signature(tool_calls)
            if current_sig == last_tool_signature:
                repeat_tool_count += 1
            else:
                last_tool_signature = current_sig
                repeat_tool_count = 1

            if repeat_tool_count == _REPEAT_TOOL_WARN_THRESHOLD:
                warn_msg = dict(
                    custom_message(
                        "repeat_tool_warning",
                        (
                            "[system reminder] You have invoked the exact same tool call "
                            f"{repeat_tool_count} times in a row. Do not repeat the same call again; "
                            "try a different approach or provide your final answer."
                        ),
                        display=False,
                    )
                )
                return AgentTurnDecision(action="continue", messages=[warn_msg])

            if repeat_tool_count >= _REPEAT_TOOL_STOP_THRESHOLD:
                final_answer = (
                    "Agent stopped after repeating the identical tool call "
                    f"{repeat_tool_count} times in a row."
                )
                stopped_by_repeat = True
                stop_msg: dict[str, Any] = {"role": "assistant", "content": final_answer}
                _emit_line(f"final: {final_answer}", active_wire, trace)
                return AgentTurnDecision(action="end", messages=[stop_msg])

            return None

        final = (
            (response.text if response is not None else None)
            or "".join(turn.streamed_parts)
            or text_from_message(turn.message)
            or ""
        )

        if not state.steer_queue.empty():
            if not turn.streamed_parts and final.strip():
                active_wire.send(TextDelta(text=final))
            return None

        if state.permission_mode == "plan" and final.strip():
            approved = await approve_plan(state, final)
            if state.abort_event.is_set():
                interrupted = True
                return AgentTurnDecision(action="end")
            feedback = (
                "Plan approved. Implement it now."
                if approved
                else "Plan not approved. Revise the plan and present it again."
            )
            return AgentTurnDecision(
                action="continue",
                messages=[dict(user_message(feedback))],
            )

        continuation = await _find_continuation_prompt(
            response,
            final,
            continuation_count,
            ctx.cwd,
            signal=state.abort_event,
        )
        if state.abort_event.is_set():
            interrupted = True
            return AgentTurnDecision(action="end")
        if continuation is not None:
            reason, continue_prompt = continuation
            continuation_count += 1
            _emit_line(f"continue: {reason}", active_wire, trace)
            return AgentTurnDecision(
                action="continue",
                messages=[dict(user_message(continue_prompt))],
            )

        final_answer = final
        completed_normally = True
        if turn.streamed_parts:
            trace.append(f"final: {final}")
        else:
            _emit_line(
                f"final: {final}" if final.strip() else "final: (empty response)",
                active_wire,
                trace,
            )
        return None

    async def on_event(event: AgentEvent) -> None:
        nonlocal initial_prompt_emitted
        if isinstance(event, MessageUpdate):
            if event.delta_type == "text_delta" and event.delta:
                active_wire.send(TextDelta(text=event.delta))
            elif event.delta_type == "thinking_delta" and event.delta:
                active_wire.send(ThinkingDelta(text=event.delta, at=time.monotonic()))
        elif isinstance(event, ToolExecutionStart):
            started_tool_args[event.tool_call_id] = event.args
            active_wire.send(
                ToolCallStarted(
                    call_id=event.tool_call_id,
                    name=event.tool_name,
                    args_preview=format_args_preview(event.args),
                    args_full=format_args_full(event.args),
                )
            )
        elif isinstance(event, ToolExecutionEnd):
            call_args = started_tool_args.pop(event.tool_call_id, {})
            result_obj = event.result
            result_text = (
                result_obj.content
                if isinstance(result_obj, ToolResult)
                else str(result_obj)
            )
            active_wire.send(
                ToolCallCompleted(
                    call_id=event.tool_call_id,
                    name=event.tool_name,
                    is_error=event.is_error,
                    outcome=event.outcome,
                    result=result_text,
                )
            )
            await run_post_tool_hooks(
                ToolCall(id=event.tool_call_id, name=event.tool_name, arguments=call_args),
                result_text,
                event.is_error,
                ctx,
                state,
                active_wire,
            )
        elif isinstance(event, MessageEnd):
            if not initial_prompt_emitted:
                initial_prompt_emitted = True
                return
            msg = event.message
            if msg.get("role") not in ("assistant", "tool_result"):
                budget.add_estimate(estimate_message_tokens(msg))
            if session is not None:
                persisted = convert_to_llm([msg])
                if persisted:
                    session.append_messages(persisted)

    agent_context = AgentContext(
        messages=prior_history,
        tools=tools,
        system_prompt=system_prompt,
    )
    loop_config = AgentLoopConfig(
        model=state.model,
        provider=state.provider,
        max_steps=step_limit,
        tool_execution="parallel",
        tool_context=ctx,
        convert_to_llm=convert_to_llm,
        prepare_request=prepare_request,
        finish_turn=finish_turn,
        before_tool_call=before_tool_call,
        after_tool_call=after_tool_call,
        get_steering_messages=get_steering_messages,
        on_truncated_tool_calls=on_truncated_tool_calls,
    )

    await run_agent_loop(
        [initial_user_msg],
        agent_context,
        loop_config,
        emit=on_event,
        signal=state.abort_event,
        stream_fn=lambda msgs, tls, sys_prompt, sig: _provider_stream_fn(
            provider, msgs, tls, sys_prompt, sig
        ),
    )

    messages = agent_context.messages
    if interrupted or state.abort_event.is_set():
        return _interrupted_result(messages, active_wire, trace)

    if completed_normally or stopped_by_repeat:
        return AgentResult(final=final_answer, trace=trace, messages=messages)

    if requests_made == 0:
        final = f"Agent reached max steps ({step_limit}) without making a request."
    else:
        final = f"Agent reached max steps ({step_limit}) without finishing."
        stop_msg = {"role": "assistant", "content": final}
        messages.append(stop_msg)
        if session is not None:
            session.append_messages([stop_msg])
    _emit_line(f"final: {final}", active_wire, trace)
    return AgentResult(final=final, trace=trace, messages=messages)
