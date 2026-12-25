"""Isolated subagent execution layered on the generic agent loop."""

from __future__ import annotations

import inspect
from dataclasses import replace
from pathlib import Path
from typing import Any

from agent_code.agent import (
    AgentContext,
    AgentEvent,
    AgentLoopConfig,
    AgentRequestUpdate,
    MessageEnd,
    PrepareRequestContext,
    ToolExecutionEnd,
    ToolExecutionStart,
    ToolExecutionUpdate,
    ToolRegistry,
    run_agent_loop,
)
from agent_code.llm import (
    CancellationSignal,
    ModelProvider,
    ToolCall,
    ToolResult,
    convert_to_llm,
    estimate_messages_tokens,
    text_from_message,
    tool_use_blocks,
    user_message,
)
from agent_code.presentation import Wire

from .compaction import ContextBudget, compact_to_budget, resolve_window
from .filesystem import ReadFileState
from .provider_stream import provider_stream
from .state import RuntimeState
from .subagent_defs import (
    SubagentDefinition,
    SubagentRequest,
    SubagentResult,
    load_subagent_definitions,
    unknown_subagent_message,
)
from .system_prompt import build_system_prompt
from .tools.context import ToolContext
from .tools.execution import (
    format_args_preview,
    make_product_tool_hooks,
    run_post_tool_hooks,
)

DEFAULT_SUBAGENT_MAX_STEPS = 30

_SUBAGENT_RUNTIME_NOTE = (
    "You are running as a subagent spawned by a parent agent. Work only on the assigned "
    "task, use your tools as needed, and finish with a concise final report that the parent "
    "can act on. Subagents cannot launch further subagents."
)


class SubagentManager:
    """Build and run isolated subagents from declarative definitions.

    Each subagent gets a fresh message history, a restricted tool registry, its own
    system prompt and read state, and shares the parent's provider, permission mode,
    abort signal, and user-approval channel. Only the final text report returns to the
    parent tool call; intermediate messages never enter the parent transcript or session.
    """

    def __init__(
        self,
        provider: ModelProvider,
        tools: ToolRegistry,
        state: RuntimeState,
        cwd: Path,
        wire: Wire,
        *,
        max_steps: int = DEFAULT_SUBAGENT_MAX_STEPS,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.state = state
        self.cwd = cwd
        self.wire = wire
        self.max_steps = max_steps

    def _select_tools(self, definition: SubagentDefinition) -> ToolRegistry:
        """Return the child registry allowed by ``definition``, always excluding ``subagent``."""
        child = ToolRegistry()
        for tool in self.tools.list():
            if tool.name == "subagent":
                continue
            if definition.tools is not None and tool.name not in definition.tools:
                continue
            child.register(tool)
        return child

    async def run(self, request: SubagentRequest, ctx: ToolContext) -> SubagentResult:
        """Execute one subagent request and return its final report or an error result."""
        definitions = load_subagent_definitions(self.cwd)
        agent_type = request.subagent_type.strip() or "general-purpose"
        definition = definitions.get(agent_type)
        if definition is None:
            return SubagentResult(
                content=unknown_subagent_message(agent_type, definitions),
                is_error=True,
                agent_type=agent_type,
            )

        child_tools = self._select_tools(definition)
        child_state = RuntimeState(
            permission_mode=self.state.permission_mode,
            model=self.state.model,
            provider=self.state.provider,
            abort_event=self.state.abort_event,
            asker=self.state.asker,
            scheduler=self.state.scheduler,
        )
        child_ctx = replace(
            ctx,
            read_state=ReadFileState(),
            state=child_state,
            subagent_runner=None,
            on_update=None,
        )

        child_wire = Wire()

        def _forward_wire(events: list[Any]) -> None:
            for event in events:
                self.wire.send(event)

        child_wire.sink = _forward_wire
        before_hook, after_hook = make_product_tool_hooks(
            child_ctx, child_state, child_tools, child_wire
        )

        base_system_prompt = build_system_prompt(self.cwd, include_subagents=False)
        system_parts = [part for part in (base_system_prompt, definition.system_prompt.strip()) if part]
        system_parts.append(_SUBAGENT_RUNTIME_NOTE)
        child_system_prompt = "\n\n".join(system_parts)

        async def _report(message: str) -> None:
            callback = ctx.on_update
            if callback is None:
                return
            pending = callback(message)
            if inspect.isawaitable(pending):
                await pending

        started_tool_args: dict[str, dict[str, Any]] = {}
        tool_call_count = 0
        request_count = 0
        last_assistant_text = ""
        assistant_stop_reason = ""

        async def _on_event(event: AgentEvent) -> None:
            nonlocal tool_call_count, last_assistant_text, assistant_stop_reason
            if isinstance(event, ToolExecutionStart):
                started_tool_args[event.tool_call_id] = event.args
                tool_call_count += 1
                await _report(
                    f"{agent_type}: {event.tool_name} {format_args_preview(event.args)}"
                )
            elif isinstance(event, ToolExecutionUpdate):
                partial = event.partial_result
                partial_text = partial.content if isinstance(partial, ToolResult) else str(partial)
                first_line = next(
                    (line.strip() for line in partial_text.splitlines() if line.strip()), ""
                )
                if first_line:
                    await _report(f"{agent_type}: {first_line[:160]}")
            elif isinstance(event, ToolExecutionEnd):
                call_args = started_tool_args.pop(event.tool_call_id, {})
                result_obj = event.result
                result_text = (
                    result_obj.content if isinstance(result_obj, ToolResult) else str(result_obj)
                )
                status = "failed" if event.is_error else (event.outcome or "done")
                await _report(f"{agent_type}: {event.tool_name} {status}")
                await run_post_tool_hooks(
                    ToolCall(id=event.tool_call_id, name=event.tool_name, arguments=call_args),
                    result_text,
                    event.is_error,
                    child_ctx,
                    child_state,
                    child_wire,
                )
            elif isinstance(event, MessageEnd) and event.message.get("role") == "assistant":
                text = text_from_message(event.message).strip()
                if text:
                    last_assistant_text = text
                reason = str(event.message.get("stop_reason", ""))
                if reason:
                    assistant_stop_reason = reason

        window = (
            self.state.context_budget.window_tokens
            if self.state.context_budget is not None
            else resolve_window(self.state.provider)
        )
        subagent_budget = ContextBudget(window_tokens=window)

        def _prepare_request(
            req: PrepareRequestContext,
            _signal: CancellationSignal | None = None,
        ) -> AgentRequestUpdate:
            messages = list(req.context.messages)
            subagent_budget.reset(estimate_messages_tokens(messages))
            if not subagent_budget.should_compact():
                return AgentRequestUpdate()
            compacted = compact_to_budget(
                messages,
                subagent_budget.target_tokens(),
                max(1, subagent_budget.target_tokens() // 2),
            )
            if compacted is None:
                return AgentRequestUpdate()
            return AgentRequestUpdate(context=replace(req.context, messages=compacted))

        async def _stream_fn(
            messages: list[dict[str, Any]],
            tools: list[Any],
            system_prompt: str | None,
            signal: CancellationSignal | None = None,
        ):
            nonlocal request_count
            request_count += 1
            async for event in provider_stream(
                self.provider, messages, tools, system_prompt, signal=signal
            ):
                yield event

        max_steps = definition.max_steps or self.max_steps
        context = AgentContext(
            messages=[],
            tools=child_tools,
            system_prompt=child_system_prompt,
        )
        config = AgentLoopConfig(
            model=self.state.model,
            provider=self.state.provider,
            max_steps=max_steps,
            tool_execution="parallel",
            tool_context=child_ctx,
            convert_to_llm=convert_to_llm,
            prepare_request=_prepare_request,
            before_tool_call=before_hook,
            after_tool_call=after_hook,
        )

        await _report(f"{agent_type}: starting — {request.description}")
        try:
            await run_agent_loop(
                [dict(user_message(request.prompt))],
                context,
                config,
                emit=_on_event,
                signal=self.state.abort_event,
                stream_fn=_stream_fn,
            )
        except Exception as exc:
            return SubagentResult(
                content=f"error: subagent failed: {exc}",
                is_error=True,
                agent_type=agent_type,
                steps=request_count,
                tool_calls=tool_call_count,
            )

        if self.state.abort_event.is_set():
            return SubagentResult(
                content="error: subagent interrupted by user",
                is_error=True,
                agent_type=agent_type,
                steps=request_count,
                tool_calls=tool_call_count,
            )

        if assistant_stop_reason in ("aborted", "error"):
            return SubagentResult(
                content=f"error: subagent stopped with reason: {assistant_stop_reason}",
                is_error=True,
                agent_type=agent_type,
                steps=request_count,
                tool_calls=tool_call_count,
            )

        last_message = context.messages[-1] if context.messages else {}
        if last_message.get("role") != "assistant" or tool_use_blocks(last_message):
            return SubagentResult(
                content=f"error: subagent reached max steps ({max_steps}) without finishing",
                is_error=True,
                agent_type=agent_type,
                steps=request_count,
                tool_calls=tool_call_count,
            )

        final_text = text_from_message(last_message).strip() or last_assistant_text.strip()
        if not final_text:
            return SubagentResult(
                content="error: subagent finished without a final response",
                is_error=True,
                agent_type=agent_type,
                steps=request_count,
                tool_calls=tool_call_count,
            )
        return SubagentResult(
            content=final_text,
            is_error=False,
            agent_type=agent_type,
            steps=request_count,
            tool_calls=tool_call_count,
        )


__all__ = [
    "DEFAULT_SUBAGENT_MAX_STEPS",
    "SubagentManager",
    "SubagentRequest",
    "SubagentResult",
]
