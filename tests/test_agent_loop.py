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
from agent_code.wire import ContextCompacted, Line, PromptEcho, ToolCallCompleted, Wire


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

    # The 2nd model request sees tool_result followed by the steered text block in one user message.
    second_call_user_msg = provider.seen_messages[1][-1]
    assert second_call_user_msg["role"] == "user"
    blocks = second_call_user_msg["content"]
    assert isinstance(blocks, list)
    assert blocks[0]["type"] == "tool_result"
    assert blocks[1] == {"type": "text", "text": "switch to plan B full text"}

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
    # The model saw the crash as a normal tool result and could answer.
    last_user = provider.seen_messages[1][-1]
    blocks = last_user["content"]
    assert blocks[0]["type"] == "tool_result"
    assert blocks[0]["is_error"] is True
    assert "tool raised ValueError" in blocks[0]["content"]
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
    blocks = provider.seen_messages[1][-1]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["c1", "c2", "c3"]
    assert [b["is_error"] for b in blocks] == [False, True, False]
    assert blocks[0]["content"] == "ok:one"
    assert blocks[2]["content"] == "ok:three"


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
    blocks = provider.seen_messages[1][-1]["content"]
    assert [b["tool_use_id"] for b in blocks] == ["c1", "c2"]
    for block in blocks:
        assert block["is_error"] is True
        assert "output token limit" in block["content"]
    assert any("refusing 2 possibly truncated tool call(s)" in line for line in result.trace)
    assert not orphan_tool_use_ids(result.messages)
    completed = [e for e in sink.events if isinstance(e, ToolCallCompleted)]
    assert [e.outcome for e in completed] == ["skipped", "skipped"]
