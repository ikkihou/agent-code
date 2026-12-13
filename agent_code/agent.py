"""Core agent turn loop: context compaction, model streaming, continuations, and tool dispatch."""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .compaction import compact_to_budget
from .context import (
    ContextBudget,
    estimate_message_tokens,
    estimate_messages_tokens,
    resolve_window,
)
from .fs_safety import SkipPolicy, load_gitignore
from .hooks import run_event_hooks
from .llm import (
    CancellationSignal,
    ModelProvider,
    ModelRequestAborted,
    ModelResponse,
    ToolCall,
)
from .llm.transform import _ANTHROPIC_CONSTRAINTS, ProtocolConstraints, transform_messages
from .llm.types import (
    assistant_message,
    make_text_block,
    make_tool_use_block,
    set_provenance,
)
from .memory import load_agent_md
from .memory import load_index as load_memory_index
from .runtime import RuntimeState
from .session import Session
from .tool_execution import (
    approve_plan,
    execute_one_tool_call,
    execute_plan_boundary_calls,
    fail_truncated_tool_calls,
    partition_tool_calls,
)
from .tools import ToolContext, ToolRegistry
from .wire import ContextCompacted, Line, PromptEcho, TextDelta, ThinkingDelta, Wire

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
    """Convert a ModelResponse into a canonical assistant message dict.

    ``provider``/``model`` provenance is recorded on the message so the transform
    layer can decide thinking-replay eligibility across providers.
    """
    if response.assistant_content:
        message = assistant_message(response.assistant_content)
    else:
        content: list[dict[str, Any]] = []
        if response.text:
            content.append(make_text_block(response.text))
        for call in response.tool_calls or []:
            content.append(make_tool_use_block(call))
        message = assistant_message(content)
    return set_provenance(message, provider, model)


def _init_turn_messages(prompt: str, session: Session | None) -> list[dict[str, Any]]:
    """Load session history (if any), append the user prompt, and persist it."""
    user_msg = {"role": "user", "content": prompt}
    messages = [*session.history, user_msg] if session and session.history else [user_msg]
    if session is not None:
        session.append_messages([user_msg])
    return messages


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


async def _stream_model_step(
    provider: ModelProvider,
    messages: list[dict[str, Any]],
    tools: ToolRegistry,
    system_prompt: str | None,
    state: RuntimeState,
    wire: Wire,
) -> tuple[ModelResponse, list[str]]:
    """Stream one model completion, forwarding deltas to ``wire`` and returning the response.

    History passes through ``transform_messages`` last, so it satisfies the target
    protocol's constraints regardless of which provider produced each turn.
    """
    constraints = getattr(provider, "constraints", None) or _ANTHROPIC_CONSTRAINTS
    assert isinstance(constraints, ProtocolConstraints)
    outbound = transform_messages(messages, constraints)
    response: ModelResponse | None = None
    streamed_parts: list[str] = []
    async for event in provider.complete_stream(
        outbound,
        tools.list(),
        system_prompt,
        signal=state.abort_event,
    ):
        if event.type == "text_delta" and event.text:
            streamed_parts.append(event.text)
            wire.send(TextDelta(text=event.text))
        elif event.type == "thinking_delta" and event.text:
            wire.send(ThinkingDelta(text=event.text, at=time.monotonic()))
        elif event.type == "completed":
            response = event.response

    if response is None:
        raise RuntimeError("provider stream ended without a completed response")
    return response, streamed_parts


async def _find_continuation_prompt(
    response: ModelResponse,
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

    if response.stop_reason == "max_tokens":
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


async def _execute_tool_batch(
    tool_calls: list[ToolCall],
    ctx: ToolContext,
    state: RuntimeState,
    tools: ToolRegistry,
    wire: Wire,
) -> list[dict[str, Any]]:
    """Run tool calls in ``tool_use`` order, parallelizing consecutive read-only groups."""
    plan_blocks = await execute_plan_boundary_calls(tool_calls, ctx, state, tools, wire)
    if plan_blocks is not None:
        return plan_blocks

    result_blocks: list[dict[str, Any]] = []
    for batch in partition_tool_calls(tool_calls, tools):
        if len(batch) == 1:
            result_blocks.append(
                await execute_one_tool_call(batch[0], ctx, state, tools, wire)
            )
        else:
            # execute_one_tool_call never raises for a tool failure, so one broken
            # call cannot discard the results of its siblings.
            results = await asyncio.gather(
                *(
                    execute_one_tool_call(call, ctx, state, tools, wire)
                    for call in batch
                )
            )
            result_blocks.extend(results)
    return result_blocks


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
    """Run the agent loop for a single user prompt (unlimited steps when ``max_steps`` is None or <= 0)."""
    resolved_cwd = cwd or Path.cwd()
    if budget is None:
        budget = state.context_budget or ContextBudget(resolve_window(state.provider))
    state.context_budget = budget

    ctx = ToolContext(
        cwd=resolved_cwd,
        skip_policy=SkipPolicy.default(gitignore=load_gitignore(resolved_cwd)),
        state=state,
    )
    messages = _init_turn_messages(prompt, session)
    budget.reset(estimate_messages_tokens(messages))

    active_wire = wire if wire is not None else Wire()
    trace: list[str] = []
    continuation_count = 0
    response: ModelResponse | None = None
    step_limit = max_steps if max_steps is not None and max_steps > 0 else None
    step_count = 0
    last_tool_signature: tuple[tuple[str, str], ...] | None = None
    repeat_tool_count = 0

    while step_limit is None or step_count < step_limit:
        step_count += 1
        if state.abort_event.is_set():
            return _interrupted_result(messages, active_wire, trace)

        messages = _maybe_compact_history(messages, budget, active_wire, trace)

        try:
            response, streamed_parts = await _stream_model_step(
                provider,
                messages,
                tools,
                system_prompt,
                state,
                active_wire,
            )
        except ModelRequestAborted:
            return _interrupted_result(messages, active_wire, trace)

        if state.abort_event.is_set():
            return _interrupted_result(messages, active_wire, trace)

        budget.observe(response.usage)
        messages.append(_build_assistant_message(response, state.provider, state.model))
        if response.usage is None:
            budget.add_estimate(estimate_message_tokens(messages[-1]))

        if not response.tool_calls:
            final = response.text or "".join(streamed_parts) or ""
            steered = state.drain_steer()
            if steered:
                if not streamed_parts and final.strip():
                    active_wire.send(TextDelta(text=final))
                steer_prompts: list[str] = []
                for item in steered:
                    trace.append(f"steer: {item.prompt}")
                    active_wire.send(PromptEcho(item.display))
                    steer_prompts.append(item.prompt)
                continuation_count = 0
                last_tool_signature = None
                repeat_tool_count = 0
                messages.append({"role": "user", "content": "\n\n".join(steer_prompts)})
                budget.add_estimate(estimate_message_tokens(messages[-1]))
                if session is not None:
                    session.append_messages(messages[-2:])
                continue

            if state.permission_mode == "plan" and final.strip():
                approved = await approve_plan(state, final)
                if state.abort_event.is_set():
                    if session is not None:
                        session.append_messages([messages[-1]])
                    return _interrupted_result(messages, active_wire, trace)
                feedback = (
                    "Plan approved. Implement it now."
                    if approved
                    else "Plan not approved. Revise the plan and present it again."
                )
                messages.append({"role": "user", "content": feedback})
                budget.add_estimate(estimate_message_tokens(messages[-1]))
                if session is not None:
                    session.append_messages(messages[-2:])
                continue

            continuation = await _find_continuation_prompt(
                response,
                final,
                continuation_count,
                ctx.cwd,
                signal=state.abort_event,
            )
            if state.abort_event.is_set():
                if session is not None:
                    session.append_messages([messages[-1]])
                return _interrupted_result(messages, active_wire, trace)
            if continuation is not None:
                reason, continue_prompt = continuation
                continuation_count += 1
                _emit_line(f"continue: {reason}", active_wire, trace)
                messages.append({"role": "user", "content": continue_prompt})
                budget.add_estimate(estimate_message_tokens(messages[-1]))
                if session is not None:
                    session.append_messages(messages[-2:])
                continue

            if streamed_parts:
                trace.append(f"final: {final}")
            else:
                _emit_line(
                    f"final: {final}" if final.strip() else "final: (empty response)",
                    active_wire,
                    trace,
                )
            if session is not None:
                session.append_messages([messages[-1]])
            return AgentResult(final=final, trace=trace, messages=messages)

        current_sig = _tool_calls_signature(response.tool_calls)
        if current_sig == last_tool_signature:
            repeat_tool_count += 1
        else:
            last_tool_signature = current_sig
            repeat_tool_count = 1

        if response.stop_reason == "max_tokens":
            _emit_line(
                f"max_tokens reached — refusing {len(response.tool_calls)} "
                "possibly truncated tool call(s)",
                active_wire,
                trace,
            )
            tool_result_blocks = fail_truncated_tool_calls(response.tool_calls, active_wire)
        else:
            tool_result_blocks = await _execute_tool_batch(
                response.tool_calls,
                ctx,
                state,
                tools,
                active_wire,
            )
        if repeat_tool_count == _REPEAT_TOOL_WARN_THRESHOLD:
            tool_result_blocks.append(
                {
                    "type": "text",
                    "text": (
                        "[system reminder] You have invoked the exact same tool call "
                        f"{repeat_tool_count} times in a row. Do not repeat the same call again; "
                        "try a different approach or provide your final answer."
                    ),
                }
            )
        if not state.abort_event.is_set():
            steered = state.drain_steer()
            if steered:
                for item in steered:
                    trace.append(f"steer: {item.prompt}")
                    active_wire.send(PromptEcho(item.display))
                    tool_result_blocks.append({"type": "text", "text": item.prompt})
                continuation_count = 0
                last_tool_signature = None
                repeat_tool_count = 0
        messages.append({"role": "user", "content": tool_result_blocks})
        budget.add_estimate(estimate_message_tokens(messages[-1]))
        if session is not None:
            session.append_messages(messages[-2:])

        if repeat_tool_count >= _REPEAT_TOOL_STOP_THRESHOLD:
            final = (
                "Agent stopped after repeating the identical tool call "
                f"{repeat_tool_count} times in a row."
            )
            stop_msg = {"role": "assistant", "content": final}
            messages.append(stop_msg)
            if session is not None:
                session.append_messages([stop_msg])
            _emit_line(f"final: {final}", active_wire, trace)
            return AgentResult(final=final, trace=trace, messages=messages)

    if response is None:
        final = f"Agent reached max steps ({step_limit}) without making a request."
    else:
        final = f"Agent reached max steps ({step_limit}) without finishing."
        stop_msg = {"role": "assistant", "content": final}
        messages.append(stop_msg)
        if session is not None:
            session.append_messages([stop_msg])
    _emit_line(f"final: {final}", active_wire, trace)
    return AgentResult(final=final, trace=trace, messages=messages)
