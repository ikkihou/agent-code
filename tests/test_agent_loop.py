"""Agent-loop integration for token-ratio compaction (MockProvider-driven)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from agent_code.agent import run_agent
from agent_code.context import ContextBudget, TokenUsage, estimate_messages_tokens
from agent_code.llm import MockProvider, ModelResponse, ModelStreamEvent, ToolCall
from agent_code.llm.transform import orphan_tool_use_ids
from agent_code.llm.types import make_text_block
from agent_code.output import OutputChunk
from agent_code.runtime import RuntimeState
from agent_code.session import Session
from agent_code.tools import Tool, ToolRegistry, default_tools
from agent_code.ui.transcript.events import event_to_chunks
from agent_code.wire import (
    ContextCompacted,
    Line,
    PromptEcho,
    ToolCallCompleted,
    ToolCallProgress,
    Wire,
)


class _RecordingSink:
    def __init__(self) -> None:
        self.events: list[Any] = []

    def send(self, batch: list[Any]) -> None:
        self.events.extend(batch)


def _collecting_wire() -> tuple[Wire, _RecordingSink]:
    wire = Wire()
    sink = _RecordingSink()
    wire.sink = sink.send
    return wire, sink


def _compaction_count(sink: _RecordingSink) -> int:
    return sum(isinstance(event, ContextCompacted) for event in sink.events)


async def _echo_async(args: dict[str, Any], ctx: Any = None) -> str:
    """Awaitable echo handler backing the test ``echo`` tool."""
    return _echo_text(args)


def _echo_text(args: dict[str, Any]) -> str:
    return str(args.get("text", ""))


def _test_tools() -> ToolRegistry:
    """Default tools plus a local ``echo`` helper used to drive tool-call loop tests."""
    registry = default_tools()
    registry.register(
        Tool(
            name="echo",
            description="Return the input text (test helper).",
            run=_echo_async,
            is_read_only=True,
        )
    )
    return registry


def _padded_history(count: int, chars: int) -> list[dict[str, Any]]:
    """Pinned task + `count` padded middle messages + one recent user message."""
    history: list[dict[str, Any]] = [
        {"role": "user", "content": "initial task"},
        {"role": "assistant", "content": "acknowledged"},
    ]
    for index in range(count):
        role = "user" if index % 2 == 0 else "assistant"
        history.append({"role": role, "content": f"middle {index} " + "x" * chars})
    history.append({"role": "user", "content": "recent working message"})
    return history


class _RecordingMockProvider(MockProvider):
    """MockProvider that records how many compactions the wire showed before a request."""

    def __init__(self, sink: _RecordingSink) -> None:
        self._sink = sink
        self.calls = 0
        self.compactions_before_call: list[int] = []
        self.request_lengths: list[int] = []

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        self.calls += 1
        self.compactions_before_call.append(_compaction_count(self._sink))
        self.request_lengths.append(len(messages))
        async for event in super().complete_stream(messages, tools, system, signal=signal):
            yield event


class _ToolThenFinalMockProvider(MockProvider):
    """MockProvider that makes one tool call first, so the loop runs two requests.

    The echoed tool text is large enough that the appended tool result pushes the
    estimate past the threshold after the first usage report -- the usage-driven path
    rather than the initial seed.
    """

    def __init__(self, sink: _RecordingSink, tool_text: str) -> None:
        self._sink = sink
        self._tool_text = tool_text
        self.calls = 0
        self.compactions_before_call: list[int] = []
        self.request_lengths: list[int] = []

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        self.calls += 1
        self.compactions_before_call.append(_compaction_count(self._sink))
        self.request_lengths.append(len(messages))
        usage = TokenUsage(input_tokens=estimate_messages_tokens(messages) + 50)
        if self.calls == 1:
            response = ModelResponse(
                tool_calls=[
                    ToolCall(id="call-1", name="echo", arguments={"text": self._tool_text})
                ],
                assistant_content=[
                    {
                        "type": "tool_use",
                        "id": "call-1",
                        "name": "echo",
                        "input": {"text": self._tool_text},
                    }
                ],
                usage=usage,
            )
        else:
            response = ModelResponse(text="done", usage=usage)
        yield ModelStreamEvent(type="completed", response=response)


class _NoUsageProvider:
    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        yield ModelStreamEvent(type="completed", response=ModelResponse(text="done"))


class _NoUsageTwoTurnProvider:
    """Usage-less provider that forces a second request via a max_tokens continuation."""

    def __init__(self, budget: ContextBudget) -> None:
        self._budget = budget
        self.estimates: list[int] = []

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        self.estimates.append(self._budget.estimated_tokens)
        if len(self.estimates) == 1:
            response = ModelResponse(text="cut off", stop_reason="max_tokens")
        else:
            response = ModelResponse(text="done")
        yield ModelStreamEvent(type="completed", response=response)


async def test_loop_compacts_before_the_first_request_when_history_is_seeded(tmp_path: Path) -> None:
    """A fresh/resumed session with long history must compact before sending anything."""
    session = Session.create(tmp_path)
    history = _padded_history(count=30, chars=400)
    session.append_messages(history)

    budget = ContextBudget(
        window_tokens=2000,
        compact_threshold=0.80,
        target_ratio=0.55,
        reserve_tokens=0,
    )
    wire, sink = _collecting_wire()
    provider = _RecordingMockProvider(sink)

    result = await run_agent(
        "next request",
        provider,
        _test_tools(),
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        session=session,
        wire=wire,
        budget=budget,
    )

    # The wire already carried the compaction when the first request went out.
    assert provider.calls == 1
    assert provider.compactions_before_call == [1]
    assert provider.request_lengths[0] < len(history) + 1
    assert _compaction_count(sink) == 1
    assert budget.compactions == 1

    # Pinned first-2 + summary + recent, and the oldest middle message is gone.
    assert result.messages[0] == history[0]
    assert result.messages[1] == history[1]
    assert str(result.messages[2]["content"]).startswith("<compacted-history>")
    assert history[2] not in result.messages


async def test_shared_budget_recompacts_at_the_start_of_each_turn(tmp_path: Path) -> None:
    """The REPL shape: one Session + RuntimeState/budget reused across run_agent calls.

    Compaction rewrites only the local list, so the next turn reloads the full
    (append-only) session history. The per-turn reset must let a second compaction
    fire before that turn's first request.
    """
    session = Session.create(tmp_path)
    history = _padded_history(count=57, chars=400)
    session.append_messages(history)

    budget = ContextBudget(
        window_tokens=2000,
        compact_threshold=0.80,
        target_ratio=0.55,
        reserve_tokens=0,
    )
    state = RuntimeState(provider="mock")
    wire, sink = _collecting_wire()
    provider = _RecordingMockProvider(sink)

    await run_agent(
        "turn one",
        provider,
        _test_tools(),
        state,
        cwd=tmp_path,
        session=session,
        wire=wire,
        budget=budget,
    )
    assert provider.compactions_before_call == [1]
    assert budget.compactions == 1
    full_history_len = len(session.history)

    await run_agent(
        "turn two",
        provider,
        _test_tools(),
        state,
        cwd=tmp_path,
        session=session,
        wire=wire,
        budget=budget,
    )

    assert provider.compactions_before_call == [1, 2]
    # The second turn's first request carries the compacted list, not the full history.
    assert provider.request_lengths[1] < full_history_len + 1
    assert budget.compactions == 2
    assert _compaction_count(sink) == 2


async def test_loop_compacts_once_when_usage_crosses_the_threshold(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    # Seeded ratio is ~76% (< 80%); the first usage report plus the tool result crosses.
    history = _padded_history(count=20, chars=1200)
    session.append_messages(history)

    budget = ContextBudget(
        window_tokens=8000,
        compact_threshold=0.80,
        target_ratio=0.55,
        reserve_tokens=0,
    )
    wire, sink = _collecting_wire()
    provider = _ToolThenFinalMockProvider(sink, tool_text="y" * 1500)

    result = await run_agent(
        "next request",
        provider,
        _test_tools(),
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        session=session,
        wire=wire,
        budget=budget,
    )

    # The first request was sent un-compacted; the second one only after a compaction.
    assert provider.compactions_before_call == [0, 1]

    compactions = [event for event in sink.events if isinstance(event, ContextCompacted)]
    assert len(compactions) == 1
    assert compactions[0].before_ratio >= 0.80
    assert compactions[0].after_ratio < compactions[0].before_ratio
    assert compactions[0].summarized_messages > 0
    assert budget.compactions == 1

    # trace carries the same line the event describes.
    assert any(line.startswith("context compacted:") for line in result.trace)

    # Shape after compaction: pinned first-2 + summary + recent messages.
    assert result.messages[0] == history[0]
    assert result.messages[1] == history[1]
    summary = result.messages[2]
    assert summary["role"] == "user"
    assert str(summary["content"]).startswith("<compacted-history>")
    # The oldest middle message was summarized away; the newest one stayed recent.
    assert history[2] not in result.messages
    assert any(
        "recent working message" in str(message.get("content")) for message in result.messages
    )
    assert provider.request_lengths[1] < provider.request_lengths[0]


async def test_loop_without_usage_accumulates_heuristic_estimates(tmp_path: Path) -> None:
    """With no usage report, the chars/4 estimate still grows across requests."""
    budget = ContextBudget(window_tokens=10000, compact_threshold=0.8, reserve_tokens=0)
    provider = _NoUsageTwoTurnProvider(budget)
    wire, sink = _collecting_wire()

    result = await run_agent(
        "x" * 4000,
        provider,
        _test_tools(),
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        wire=wire,
        budget=budget,
    )

    assert result.final == "done"
    assert len(provider.estimates) == 2
    # Seeded from the prompt (4000 chars // 4), then grown by the assistant reply and
    # the max_tokens continuation message.
    assert provider.estimates[0] == 1000
    assert provider.estimates[1] > provider.estimates[0]
    # Far below the threshold: no compaction, and no crash from the missing usage.
    assert budget.compactions == 0
    assert not [event for event in sink.events if isinstance(event, ContextCompacted)]


async def test_loop_skips_compaction_when_no_safe_boundary_exists(tmp_path: Path) -> None:
    # The seed alone pushes past the threshold, but a single message has no safe
    # middle to summarize: emit a warning and keep going instead of crashing.
    budget = ContextBudget(window_tokens=1000, compact_threshold=0.5, reserve_tokens=0)
    wire, sink = _collecting_wire()

    result = await run_agent(
        "x" * 4000,
        _NoUsageProvider(),
        _test_tools(),
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        wire=wire,
        budget=budget,
    )

    assert result.final == "done"
    assert budget.compactions == 0
    assert any("compaction skipped" in line for line in result.trace)
    assert any(
        isinstance(event, Line) and "compaction skipped" in event.text for event in sink.events
    )


def test_context_compacted_event_renders_one_dim_line() -> None:
    event = ContextCompacted(before_ratio=0.94, after_ratio=0.51, summarized_messages=11)
    chunks = event_to_chunks(event)

    assert len(chunks) == 1
    assert "context compacted: 94% \u2192 51% (11 messages summarized)" in chunks[0].text
    assert chunks[0].format == "plain"
    assert any(span.role == "muted" for span in chunks[0].spans)
    assert "[dim]" not in chunks[0].text


async def test_run_agent_has_no_step_cap_by_default_for_long_horizon_tasks(tmp_path: Path) -> None:
    """By default (max_steps=None), run_agent runs >20 distinct tool steps until completion."""

    class _LongHorizonProvider:
        def __init__(self, total_tool_steps: int) -> None:
            self.total_tool_steps = total_tool_steps
            self.calls = 0

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            if self.calls <= self.total_tool_steps:
                call_id = f"call-{self.calls}"
                arg_text = f"step-{self.calls}"
                response = ModelResponse(
                    tool_calls=[ToolCall(id=call_id, name="echo", arguments={"text": arg_text})],
                    assistant_content=[
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": "echo",
                            "input": {"text": arg_text},
                        }
                    ],
                )
            else:
                response = ModelResponse(text="completed after 25 steps")
            yield ModelStreamEvent(type="completed", response=response)

    provider = _LongHorizonProvider(total_tool_steps=25)
    result = await run_agent(
        "run a 25-step task",
        provider,
        _test_tools(),
        RuntimeState(provider="mock"),
        cwd=tmp_path,
    )

    assert result.final == "completed after 25 steps"
    assert provider.calls == 26


async def test_run_agent_stops_infinite_identical_tool_call_loops_and_keeps_roles_alternating(
    tmp_path: Path,
) -> None:
    """Repeating the exact same tool call warns on the 3rd repeat and stops on the 4th,
    leaving session history ending with an assistant message."""

    class _StuckProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            self.seen_messages.append(list(messages))
            call_id = f"stuck-{self.calls}"
            response = ModelResponse(
                tool_calls=[ToolCall(id=call_id, name="echo", arguments={"text": "same"})],
                assistant_content=[
                    {
                        "type": "tool_use",
                        "id": call_id,
                        "name": "echo",
                        "input": {"text": "same"},
                    }
                ],
            )
            yield ModelStreamEvent(type="completed", response=response)

    session = Session.create(tmp_path)
    provider = _StuckProvider()
    result = await run_agent(
        "loop forever",
        provider,
        _test_tools(),
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        session=session,
    )

    assert provider.calls == 4
    assert "repeating the identical tool call 4 times" in result.final
    # The 4th call received the warning injected after the 3rd identical call.
    fourth_call_last_user = provider.seen_messages[3][-1]
    assert "[system reminder]" in str(fourth_call_last_user["content"])
    # Session ends on an assistant message so the next turn does not have two adjacent user messages.
    assert session.history[-1]["role"] == "assistant"


async def test_run_agent_injects_promoted_steer_prompt_after_tool_batch(tmp_path: Path) -> None:
    """When a queued prompt is promoted to steer during a tool step, run_agent emits
    PromptEcho after ToolCallCompleted and appends a text block to the tool_result user message."""
    state = RuntimeState(provider="mock")

    class _SteeredToolProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            self.seen_messages.append([dict(m) for m in messages])
            if self.calls == 1:
                state.enqueue_input("switch to plan B full text", display="switch to plan B")
                assert state.promote_to_steer() == 1
                response = ModelResponse(
                    tool_calls=[ToolCall(id="call-1", name="echo", arguments={"text": "ping"})],
                    assistant_content=[
                        {
                            "type": "tool_use",
                            "id": "call-1",
                            "name": "echo",
                            "input": {"text": "ping"},
                        }
                    ],
                )
            else:
                response = ModelResponse(text="switched to plan B")
            yield ModelStreamEvent(type="completed", response=response)

    session = Session.create(tmp_path)
    wire, sink = _collecting_wire()
    provider = _SteeredToolProvider()

    result = await run_agent(
        "start plan A",
        provider,
        _test_tools(),
        state,
        cwd=tmp_path,
        session=session,
        wire=wire,
    )

    assert result.final == "switched to plan B"
    assert provider.calls == 2
    assert any("steer: switch to plan B full text" in entry for entry in result.trace)

    # PromptEcho is emitted right after ToolCallCompleted.
    event_types = [type(e) for e in sink.events if isinstance(e, (ToolCallCompleted, PromptEcho))]
    assert event_types == [ToolCallCompleted, PromptEcho]
    echo_event = next(e for e in sink.events if isinstance(e, PromptEcho))
    assert echo_event.text == "switch to plan B"

    # The 2nd model request sees a standalone ToolResultMessage followed by the steered user message.
    tool_result_msg = provider.seen_messages[1][-2]
    assert tool_result_msg["role"] == "tool_result"
    assert tool_result_msg["tool_call_id"] == "call-1"
    assert tool_result_msg["content"] == "ping"
    second_call_user_msg = provider.seen_messages[1][-1]
    assert second_call_user_msg == {"role": "user", "content": "switch to plan B full text"}

    # Fallback session replay (without .transcript.jsonl) also synthesizes the steered user prompt.
    replayed_texts = [item.text for item in session.replay_items() if isinstance(item, OutputChunk)]
    assert any("switch to plan B full text" in t for t in replayed_texts)


async def test_run_agent_injects_promoted_steer_prompt_after_prose_step(tmp_path: Path) -> None:
    """If the user promotes a steer prompt while a prose-only step is streaming,
    run_agent appends the steered user prompt and continues the loop instead of stopping."""
    state = RuntimeState(provider="mock")

    class _SteeredProseProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            self.seen_messages.append([dict(m) for m in messages])
            if self.calls == 1:
                state.enqueue_input("also check edge cases")
                state.promote_to_steer()
                response = ModelResponse(text="initial answer")
            else:
                response = ModelResponse(text="updated answer with edge cases")
            yield ModelStreamEvent(type="completed", response=response)

    wire, sink = _collecting_wire()
    provider = _SteeredProseProvider()

    result = await run_agent(
        "explain x",
        provider,
        _test_tools(),
        state,
        cwd=tmp_path,
        wire=wire,
    )

    assert result.final == "updated answer with edge cases"
    assert provider.calls == 2
    assert provider.seen_messages[1][-1] == {"role": "user", "content": "also check edge cases"}
    assert any(isinstance(e, PromptEcho) and e.text == "also check edge cases" for e in sink.events)


async def test_run_agent_leaves_unpromoted_input_queue_for_next_turn(tmp_path: Path) -> None:
    """Prompts in input_queue that have not been promoted via promote_to_steer()
    remain queued for the next turn rather than being consumed mid-turn."""
    state = RuntimeState(provider="mock")
    state.enqueue_input("next turn task")
    wire, sink = _collecting_wire()

    result = await run_agent(
        "current turn task",
        _NoUsageProvider(),
        _test_tools(),
        state,
        cwd=tmp_path,
        wire=wire,
    )

    assert result.final == "done"
    assert not any(isinstance(e, PromptEcho) for e in sink.events)
    queued, steering = state.pending_prompts_snapshot()
    assert queued == ["next turn task"]
    assert steering == []


# ---- failure containment and truncated responses -----------------------------


async def test_run_agent_continues_after_a_tool_crashes(tmp_path: Path) -> None:
    """A tool that raises must come back as an error tool_result, not end the run."""
    ran: list[str] = []

    async def _boom(args: dict[str, Any], ctx: Any = None) -> str:
        ran.append("boom")
        raise ValueError("every_seconds must be a number")

    tools = _test_tools()
    tools.register(Tool(name="boom", description="Always raises (test helper).", run=_boom))

    class _CrashThenFinalProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            self.seen_messages.append(list(messages))
            if self.calls == 1:
                response = ModelResponse(
                    tool_calls=[ToolCall(id="call-1", name="boom", arguments={"x": 1})],
                    assistant_content=[
                        {"type": "tool_use", "id": "call-1", "name": "boom", "input": {"x": 1}}
                    ],
                )
            else:
                response = ModelResponse(text="recovered")
            yield ModelStreamEvent(type="completed", response=response)

    session = Session.create(tmp_path)
    provider = _CrashThenFinalProvider()
    result = await run_agent(
        "try the broken tool",
        provider,
        tools,
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        session=session,
    )

    assert result.final == "recovered"
    assert provider.calls == 2
    assert ran == ["boom"]
    # The model saw the crash as a normal ToolResultMessage and could answer.
    last_tool_result = provider.seen_messages[1][-1]
    assert last_tool_result["role"] == "tool_result"
    assert last_tool_result["is_error"] is True
    assert "tool raised ValueError" in last_tool_result["content"]
    # Every tool_use is still answered in the persisted history.
    assert not orphan_tool_use_ids(session.history)


async def test_run_agent_keeps_sibling_results_when_one_parallel_tool_crashes(
    tmp_path: Path,
) -> None:
    async def _ok(args: dict[str, Any], ctx: Any = None) -> str:
        return f"ok:{args.get('text', '')}"

    async def _boom(args: dict[str, Any], ctx: Any = None) -> str:
        raise RuntimeError("kaboom")

    tools = _test_tools()
    tools.register(Tool(name="ok", description="Returns text.", run=_ok, is_read_only=True))
    tools.register(Tool(name="boom", description="Raises.", run=_boom, is_read_only=True))

    class _ParallelProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            self.seen_messages.append(list(messages))
            if self.calls == 1:
                calls = [
                    ToolCall(id="c1", name="ok", arguments={"text": "one"}),
                    ToolCall(id="c2", name="boom", arguments={}),
                    ToolCall(id="c3", name="ok", arguments={"text": "three"}),
                ]
                response = ModelResponse(
                    tool_calls=calls,
                    assistant_content=[
                        {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments}
                        for c in calls
                    ],
                )
            else:
                response = ModelResponse(text="done")
            yield ModelStreamEvent(type="completed", response=response)

    provider = _ParallelProvider()
    result = await run_agent(
        "run three", provider, tools, RuntimeState(provider="mock"), cwd=tmp_path
    )

    assert result.final == "done"
    tool_results = [m for m in provider.seen_messages[1] if m["role"] == "tool_result"]
    assert [m["tool_call_id"] for m in tool_results] == ["c1", "c2", "c3"]
    assert [m["is_error"] for m in tool_results] == [False, True, False]
    assert tool_results[0]["content"] == "ok:one"
    assert tool_results[2]["content"] == "ok:three"


async def test_run_agent_refuses_tool_calls_from_a_truncated_response(tmp_path: Path) -> None:
    """max_tokens means the argument text may be cut mid-JSON: run nothing."""
    ran: list[str] = []

    async def _record(args: dict[str, Any], ctx: Any = None) -> str:
        ran.append(str(args))
        return "ran"

    tools = _test_tools()
    tools.register(
        Tool(name="write", description="Records the call (test helper).", run=_record)
    )

    class _TruncatedProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, Any]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            self.seen_messages.append(list(messages))
            if self.calls == 1:
                response = ModelResponse(
                    text="writing now",
                    tool_calls=[
                        ToolCall(id="c1", name="write", arguments={"content": "half a fi"}),
                        ToolCall(id="c2", name="write", arguments={"content": "second"}),
                    ],
                    assistant_content=[
                        make_text_block("writing now"),
                        {"type": "tool_use", "id": "c1", "name": "write", "input": {"content": "half a fi"}},
                        {"type": "tool_use", "id": "c2", "name": "write", "input": {"content": "second"}},
                    ],
                    stop_reason="max_tokens",
                )
            else:
                response = ModelResponse(text="re-issued")
            yield ModelStreamEvent(type="completed", response=response)

    wire, sink = _collecting_wire()
    provider = _TruncatedProvider()
    result = await run_agent(
        "write two files",
        provider,
        tools,
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        wire=wire,
    )

    assert ran == []
    assert result.final == "re-issued"
    assert provider.calls == 2
    tool_results = [m for m in provider.seen_messages[1] if m["role"] == "tool_result"]
    assert [m["tool_call_id"] for m in tool_results] == ["c1", "c2"]
    for msg in tool_results:
        assert msg["is_error"] is True
        assert "output token limit" in msg["content"]
    assert any("refusing 2 possibly truncated tool call(s)" in line for line in result.trace)
    assert not orphan_tool_use_ids(result.messages)
    completed = [e for e in sink.events if isinstance(e, ToolCallCompleted)]
    assert [e.outcome for e in completed] == ["skipped", "skipped"]


# ---- agent_code.core: loop, events, hooks, and queues ------------------------


def test_pending_message_queue_and_agent_queues_modes() -> None:
    from agent_code.core.queues import AgentQueues, PendingMessageQueue
    from agent_code.llm.types import user_message

    q_one = PendingMessageQueue[dict[str, Any]](mode="one-at-a-time")
    q_one.enqueue(user_message("m1"))
    q_one.enqueue(user_message("m2"))
    assert q_one.peek() == [{"role": "user", "content": "m1"}]
    assert q_one.drain() == [{"role": "user", "content": "m1"}]
    assert q_one.drain() == [{"role": "user", "content": "m2"}]
    assert not q_one.has_items()

    q_all = PendingMessageQueue[dict[str, Any]](mode="all")
    q_all.enqueue(user_message("a"))
    q_all.enqueue(user_message("b"))
    assert len(q_all.drain()) == 2
    assert not q_all.has_items()

    queues = AgentQueues(steering_mode="one-at-a-time", follow_up_mode="all")
    queues.follow_up_message(user_message("follow-1"))
    queues.follow_up_message(user_message("follow-2"))
    assert len(queues.peek_queued_messages()) == 2
    queues.steer(user_message("steer-1"))
    # Steering takes precedence over follow-up in peek_queued_messages
    assert queues.peek_queued_messages() == [{"role": "user", "content": "steer-1"}]
    assert queues.drain_steering() == [{"role": "user", "content": "steer-1"}]
    assert len(queues.drain_follow_up()) == 2
    assert not queues.has_queued_messages()


async def test_core_loop_emits_lifecycle_events_and_applies_hooks() -> None:
    from agent_code.core import (
        AgentContext,
        AgentEvent,
        AgentLoopConfig,
        AgentRequestUpdate,
        AgentTurnDecision,
        run_agent_loop,
    )
    from agent_code.core.queues import AgentQueues
    from agent_code.llm import ToolResult
    from agent_code.llm.types import custom_message, user_message

    queues = AgentQueues()
    events: list[AgentEvent] = []
    seen_models: list[str] = []
    seen_requests: list[list[dict[str, Any]]] = []

    async def _tool_fn(args: dict[str, Any], _ctx: Any, on_update: Any = None) -> ToolResult:
        if on_update is not None:
            on_update("in-progress")
        queues.follow_up_message(user_message("follow-up question"))
        return ToolResult(content=f"out:{args['x']}", details={"x": args["x"]})

    tool = Tool(
        name="work",
        description="Work tool",
        run=_tool_fn,
        parameters={
            "type": "object",
            "properties": {"x": {"type": "string"}},
            "required": ["x"],
        },
    )

    call_idx = 0

    async def _stream_fn(
        messages: list[dict[str, Any]],
        _tools: list[Tool],
        _sys: str | None,
        _sig: Any,
    ):
        nonlocal call_idx
        call_idx += 1
        seen_requests.append(list(messages))
        if call_idx == 1:
            yield ModelStreamEvent(
                type="completed",
                response=ModelResponse(
                    tool_calls=[ToolCall(id="t1", name="work", arguments={"x": "v1"})],
                    assistant_content=[
                        {"type": "tool_use", "id": "t1", "name": "work", "input": {"x": "v1"}}
                    ],
                ),
            )
        elif call_idx == 2:
            yield ModelStreamEvent(type="text_delta", text="first ")
            yield ModelStreamEvent(type="text_delta", text="done")
            yield ModelStreamEvent(type="completed", response=ModelResponse(text="first done"))
        else:
            yield ModelStreamEvent(type="completed", response=ModelResponse(text="follow-up done"))

    context = AgentContext(
        messages=[
            custom_message("note", "included custom note", display=False),
            custom_message("excluded", "hidden note", display=False, exclude_from_context=True),
        ],
        tools=[tool],
    )
    config = AgentLoopConfig(
        model="initial-model",
        provider="mock",
        prepare_request=lambda req, _sig=None: (
            seen_models.append(req.model)
            or AgentRequestUpdate(model="routed-model")
        ),
        get_steering_messages=queues.drain_steering,
        get_follow_up_messages=queues.drain_follow_up,
    )

    new_msgs = await run_agent_loop(
        [user_message("start")],
        context,
        config,
        emit=events.append,
        stream_fn=_stream_fn,
    )

    assert call_idx == 3
    assert seen_models == ["initial-model", "routed-model", "routed-model"]
    # convert_to_llm converted the non-excluded custom message to a user message and dropped the excluded one
    assert seen_requests[0][0] == {"role": "user", "content": "included custom note"}
    assert all(m.get("content") != "hidden note" for m in seen_requests[0])
    # Request 2 received a standalone ToolResultMessage
    assert any(
        m.get("role") == "tool_result" and m.get("tool_call_id") == "t1"
        for m in seen_requests[1]
    )
    # Request 3 received the follow-up message after the first prose completion
    assert seen_requests[2][-1] == {"role": "user", "content": "follow-up question"}

    event_types = [e.type for e in events]
    assert event_types[0] == "agent_start"
    assert "step_start" in event_types
    assert "step_end" in event_types
    assert "tool_execution_start" in event_types
    assert "tool_execution_update" in event_types
    assert "tool_execution_end" in event_types
    assert event_types[-1] == "agent_end"
    assert [m["role"] for m in new_msgs] == [
        "user",
        "assistant",
        "tool_result",
        "assistant",
        "user",
        "assistant",
    ]

    # finish_turn with action="end" stops immediately before polling follow-up queue
    queues.follow_up_message(user_message("should not run"))
    end_calls = 0

    async def _end_stream_fn(
        _messages: list[dict[str, Any]],
        _tools: list[Tool],
        _sys: str | None,
        _sig: Any,
    ):
        nonlocal end_calls
        end_calls += 1
        yield ModelStreamEvent(type="completed", response=ModelResponse(text="stop here"))

    await run_agent_loop(
        [user_message("once")],
        AgentContext(messages=[]),
        AgentLoopConfig(
            finish_turn=lambda _turn, _sig=None: AgentTurnDecision(action="end"),
            get_follow_up_messages=queues.drain_follow_up,
        ),
        stream_fn=_end_stream_fn,
    )
    assert end_calls == 1
    assert queues.has_queued_messages()


async def test_agent_state_machine_retains_history_and_resets_turn_registers(
    tmp_path: Path,
) -> None:
    """The Agent state machine retains messages across turns and resets per-run registers."""
    from agent_code.agent import Agent

    seen_requests: list[list[dict[str, Any]]] = []

    class _RecordingProvider:
        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            seen_requests.append([dict(m) for m in messages])
            reply = f"reply-{len(seen_requests)}"
            yield ModelStreamEvent(type="text_delta", text=reply)
            yield ModelStreamEvent(type="completed", response=ModelResponse(text=reply))

    state = RuntimeState(provider="mock", model="mock-1")
    agent = Agent(
        provider=_RecordingProvider(),
        tools=_test_tools(),
        state=state,
        cwd=tmp_path,
    )

    res1 = await agent.run("first question")
    assert res1.final == "reply-1"
    assert agent.requests_made == 1
    assert len(agent.messages) == 2

    res2 = await agent.run("second question")
    assert res2.final == "reply-2"
    # Per-run register was reset before turn 2, while conversation history accumulated
    assert agent.requests_made == 1
    assert len(agent.messages) == 4
    assert [m["role"] for m in seen_requests[1]] == ["user", "assistant", "user"]


async def test_message_end_persists_each_message_once_and_tool_progress_is_wired(
    tmp_path: Path,
) -> None:
    """``MessageEnd`` is the single commit boundary (including the initial prompt), and
    core ``ToolExecutionUpdate`` events surface as wire ``ToolCallProgress`` events."""
    from agent_code.llm import ToolResult

    class _ProgressProvider:
        def __init__(self) -> None:
            self.calls = 0

        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            self.calls += 1
            if self.calls == 1:
                response = ModelResponse(
                    tool_calls=[ToolCall(id="c1", name="work", arguments={"x": "1"})],
                    assistant_content=[
                        {"type": "tool_use", "id": "c1", "name": "work", "input": {"x": "1"}}
                    ],
                )
            else:
                response = ModelResponse(text="done")
            yield ModelStreamEvent(type="completed", response=response)

    async def _work(args: dict[str, Any], _ctx: Any = None, on_update: Any = None) -> ToolResult:
        if on_update is not None:
            on_update("half")
        return ToolResult(content=f"full:{args['x']}")

    tools = ToolRegistry()
    tools.register(Tool(name="work", description="Work tool", run=_work))
    session = Session.create(tmp_path)
    wire, sink = _collecting_wire()
    result = await run_agent(
        "hello",
        _ProgressProvider(),
        tools,
        RuntimeState(provider="mock"),
        cwd=tmp_path,
        session=session,
        wire=wire,
    )

    assert result.final == "done"
    assert any(
        isinstance(event, ToolCallProgress) and event.text == "half"
        for event in sink.events
    )
    history = session.history
    assert [m["role"] for m in history] == ["user", "assistant", "tool_result", "assistant"]
    assert sum(1 for m in history if m.get("role") == "user" and m.get("content") == "hello") == 1
