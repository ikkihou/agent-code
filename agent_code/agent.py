"""Stateful Agent state machine composing product policy over the stateless core loop."""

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
    calls_from_blocks,
    convert_to_llm,
    custom_message,
    text_from_message,
    tool_use_blocks,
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


class Agent:
    """Stateful agent state machine responsible for product policy outside ``run_agent_loop``.

    Owns conversation history, context compaction, token budget tracking, tool confirmation
    and post-tool hooks, repeat tool-call circuit breaking, plan-mode approval, auto-continuation,
    mid-turn steering, and Wire event translation.
    """

    def __init__(
        self,
        provider: ModelProvider,
        tools: ToolRegistry,
        state: RuntimeState,
        *,
        max_steps: int | None = None,
        cwd: Path | None = None,
        session: Session | None = None,
        system_prompt: str | None = None,
        wire: Wire | None = None,
        budget: ContextBudget | None = None,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.state = state
        self.cwd = cwd or Path.cwd()
        self.session = session
        self.system_prompt = system_prompt
        self.wire = wire if wire is not None else Wire()
        self.step_limit = max_steps if max_steps is not None and max_steps > 0 else None

        if budget is None:
            budget = state.context_budget or ContextBudget(resolve_window(state.provider))
        self.budget = budget
        self.state.context_budget = budget

        self.tool_context = ToolContext(
            cwd=self.cwd,
            skip_policy=SkipPolicy.default(gitignore=load_gitignore(self.cwd)),
            state=self.state,
        )
        self.messages: list[dict[str, Any]] = (
            list(session.history) if session and session.history else []
        )

        # Per-run state machine registers
        self.trace: list[str] = []
        self.continuation_count = 0
        self.last_tool_signature: tuple[tuple[str, str], ...] | None = None
        self.repeat_tool_count = 0
        self.interrupted = False
        self.completed_normally = False
        self.stopped_by_repeat = False
        self.final_answer = ""
        self.requests_made = 0
        self._initial_prompt_emitted = False
        self._started_tool_args: dict[str, dict[str, Any]] = {}

    def _reset_run_state(self) -> None:
        """Reset per-run state machine registers before starting a new turn."""
        self.trace = []
        self.continuation_count = 0
        self.last_tool_signature = None
        self.repeat_tool_count = 0
        self.interrupted = False
        self.completed_normally = False
        self.stopped_by_repeat = False
        self.final_answer = ""
        self.requests_made = 0
        self._initial_prompt_emitted = False
        self._started_tool_args = {}

    def _prepare_request(
        self,
        req: PrepareRequestContext,
        _signal: CancellationSignal | None = None,
    ) -> AgentRequestUpdate:
        """Compact history to budget immediately before each model request."""
        self.requests_made += 1
        compacted = _maybe_compact_history(
            req.context.messages,
            self.budget,
            self.wire,
            self.trace,
        )
        return AgentRequestUpdate(
            context=replace(req.context, messages=compacted),
        )

    def _on_truncated_tool_calls(self, calls: list[ToolCall]) -> None:
        """Emit a warning when tool calls are refused due to output token truncation."""
        _emit_line(
            f"max_tokens reached — refusing {len(calls)} "
            "possibly truncated tool call(s)",
            self.wire,
            self.trace,
        )

    def _get_steering_messages(self) -> list[dict[str, Any]]:
        """Drain promoted steering prompts, reset loop counters, and emit prompt echoes."""
        if self.state.abort_event.is_set():
            return []
        steered = self.state.drain_steer()
        if not steered:
            return []
        self.continuation_count = 0
        self.last_tool_signature = None
        self.repeat_tool_count = 0
        steer_prompts: list[str] = []
        for item in steered:
            self.trace.append(f"steer: {item.prompt}")
            self.wire.send(PromptEcho(item.display))
            steer_prompts.append(item.prompt)
        return [dict(user_message("\n\n".join(steer_prompts)))]

    async def _finish_turn(
        self,
        turn: AgentTurnContext,
        signal: CancellationSignal | None = None,
    ) -> AgentTurnDecision | None:
        """Evaluate turn outcome: token budget, repeat-tool circuit breaker, plan mode, and continuation."""
        if turn.aborted or (signal is not None and signal.is_set()):
            self.interrupted = True
            return AgentTurnDecision(action="end")

        response = turn.response
        if response is not None:
            self.budget.observe(response.usage)
            if response.usage is None:
                self.budget.add_estimate(estimate_message_tokens(turn.message))
        for tr in turn.tool_results:
            self.budget.add_estimate(estimate_message_tokens(tr))

        tool_calls = (
            list(response.tool_calls)
            if response and response.tool_calls
            else calls_from_blocks(tool_use_blocks(turn.message))
        )
        if tool_calls or turn.tool_results:
            if tool_calls:
                current_sig = _tool_calls_signature(tool_calls)
                if current_sig == self.last_tool_signature:
                    self.repeat_tool_count += 1
                else:
                    self.last_tool_signature = current_sig
                    self.repeat_tool_count = 1

                if self.repeat_tool_count == _REPEAT_TOOL_WARN_THRESHOLD:
                    warn_msg = dict(
                        custom_message(
                            "repeat_tool_warning",
                            (
                                "[system reminder] You have invoked the exact same tool call "
                                f"{self.repeat_tool_count} times in a row. Do not repeat the same call again; "
                                "try a different approach or provide your final answer."
                            ),
                            display=False,
                        )
                    )
                    return AgentTurnDecision(action="continue", messages=[warn_msg])

                if self.repeat_tool_count >= _REPEAT_TOOL_STOP_THRESHOLD:
                    self.final_answer = (
                        "Agent stopped after repeating the identical tool call "
                        f"{self.repeat_tool_count} times in a row."
                    )
                    self.stopped_by_repeat = True
                    stop_msg: dict[str, Any] = {"role": "assistant", "content": self.final_answer}
                    _emit_line(f"final: {self.final_answer}", self.wire, self.trace)
                    return AgentTurnDecision(action="end", messages=[stop_msg])

            return None

        final = (
            (response.text if response is not None else None)
            or "".join(turn.streamed_parts)
            or text_from_message(turn.message)
            or ""
        )

        if not self.state.steer_queue.empty():
            if not turn.streamed_parts and final.strip():
                self.wire.send(TextDelta(text=final))
            return None

        if self.state.permission_mode == "plan" and final.strip():
            approved = await approve_plan(self.state, final)
            if self.state.abort_event.is_set():
                self.interrupted = True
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
            self.continuation_count,
            self.tool_context.cwd,
            signal=self.state.abort_event,
        )
        if self.state.abort_event.is_set():
            self.interrupted = True
            return AgentTurnDecision(action="end")
        if continuation is not None:
            reason, continue_prompt = continuation
            self.continuation_count += 1
            _emit_line(f"continue: {reason}", self.wire, self.trace)
            return AgentTurnDecision(
                action="continue",
                messages=[dict(user_message(continue_prompt))],
            )

        self.final_answer = final
        self.completed_normally = True
        if turn.streamed_parts:
            self.trace.append(f"final: {final}")
        else:
            _emit_line(
                f"final: {final}" if final.strip() else "final: (empty response)",
                self.wire,
                self.trace,
            )
        return None

    async def _on_event(self, event: AgentEvent) -> None:
        """Translate core loop events into Wire notifications, post-tool hooks, and session writes."""
        if isinstance(event, MessageUpdate):
            if event.delta_type == "text_delta" and event.delta:
                self.wire.send(TextDelta(text=event.delta))
            elif event.delta_type == "thinking_delta" and event.delta:
                self.wire.send(ThinkingDelta(text=event.delta, at=time.monotonic()))
        elif isinstance(event, ToolExecutionStart):
            self._started_tool_args[event.tool_call_id] = event.args
            self.wire.send(
                ToolCallStarted(
                    call_id=event.tool_call_id,
                    name=event.tool_name,
                    args_preview=format_args_preview(event.args),
                    args_full=format_args_full(event.args),
                )
            )
        elif isinstance(event, ToolExecutionEnd):
            call_args = self._started_tool_args.pop(event.tool_call_id, {})
            result_obj = event.result
            result_text = (
                result_obj.content
                if isinstance(result_obj, ToolResult)
                else str(result_obj)
            )
            self.wire.send(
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
                self.tool_context,
                self.state,
                self.wire,
            )
        elif isinstance(event, MessageEnd):
            if not self._initial_prompt_emitted:
                self._initial_prompt_emitted = True
                return
            msg = event.message
            if msg.get("role") not in ("assistant", "tool_result"):
                self.budget.add_estimate(estimate_message_tokens(msg))
            if self.session is not None:
                persisted = convert_to_llm([msg])
                if persisted:
                    self.session.append_messages(persisted)

    async def run(self, prompt: str) -> AgentResult:
        """Execute a user prompt turn through the state machine and stateless ``run_agent_loop``."""
        self._reset_run_state()
        prior_history = (
            list(self.session.history)
            if self.session and self.session.history
            else list(self.messages)
        )
        initial_user_msg = dict(user_message(prompt))
        if self.session is not None:
            self.session.append_messages([initial_user_msg])
        self.budget.reset(estimate_messages_tokens([*prior_history, initial_user_msg]))

        before_tool_call, after_tool_call = make_product_tool_hooks(
            self.tool_context, self.state, self.tools, self.wire
        )

        agent_context = AgentContext(
            messages=prior_history,
            tools=self.tools,
            system_prompt=self.system_prompt,
        )
        loop_config = AgentLoopConfig(
            model=self.state.model,
            provider=self.state.provider,
            max_steps=self.step_limit,
            tool_execution="parallel",
            tool_context=self.tool_context,
            convert_to_llm=convert_to_llm,
            prepare_request=self._prepare_request,
            finish_turn=self._finish_turn,
            before_tool_call=before_tool_call,
            after_tool_call=after_tool_call,
            get_steering_messages=self._get_steering_messages,
            on_truncated_tool_calls=self._on_truncated_tool_calls,
        )

        await run_agent_loop(
            [initial_user_msg],
            agent_context,
            loop_config,
            emit=self._on_event,
            signal=self.state.abort_event,
            stream_fn=lambda msgs, tls, sys_prompt, sig: _provider_stream_fn(
                self.provider, msgs, tls, sys_prompt, sig
            ),
        )

        self.messages = agent_context.messages
        if self.interrupted or self.state.abort_event.is_set():
            return _interrupted_result(self.messages, self.wire, self.trace)

        if self.completed_normally or self.stopped_by_repeat:
            return AgentResult(final=self.final_answer, trace=self.trace, messages=self.messages)

        if self.requests_made == 0:
            final = f"Agent reached max steps ({self.step_limit}) without making a request."
        else:
            final = f"Agent reached max steps ({self.step_limit}) without finishing."
            stop_msg = {"role": "assistant", "content": final}
            self.messages.append(stop_msg)
            if self.session is not None:
                self.session.append_messages([stop_msg])
        _emit_line(f"final: {final}", self.wire, self.trace)
        return AgentResult(final=final, trace=self.trace, messages=self.messages)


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
    """Instantiate an ``Agent`` state machine and run a single user prompt turn."""
    agent = Agent(
        provider=provider,
        tools=tools,
        state=state,
        max_steps=max_steps,
        cwd=cwd,
        session=session,
        system_prompt=system_prompt,
        wire=wire,
        budget=budget,
    )
    return await agent.run(prompt)
