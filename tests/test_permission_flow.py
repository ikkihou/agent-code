"""Direct unit tests for the tool_execution module: permission flow, confirmation
routing, the plan boundary, parallel grouping, and failure containment.

Everything goes through pure functions / a fake asker; no real user files and no network
requests.
"""

from __future__ import annotations

import asyncio
from typing import Any

from agent_code.coding_agent import RuntimeState
from agent_code.coding_agent.core.tools import execution as tool_execution
from agent_code.llm import ToolCall


async def _async_true(request: object) -> bool:
    return True


async def _async_false(request: object) -> bool:
    return False


async def _async_one(request: object) -> int:
    return 1


def _recording_asker_factory(requests: list[Any]) -> Any:
    async def _ask(request: Any) -> bool:
        requests.append(request)
        return True

    return _ask

from agent_code.agent import partition_tool_calls
from agent_code.coding_agent import Tool, ToolContext, ToolRegistry
from agent_code.coding_agent.core.tools.execution import (
    approve_plan,
    execute_one_tool_call,
    execute_plan_boundary_calls,
    fail_truncated_tool_calls,
)
from agent_code.presentation import (
    CommandPreview,
    DiffPreview,
    ToolCallCompleted,
    ToolCallStarted,
    Wire,
)


def _tool(name: str, *, read_only: bool = False, output: str = "ok") -> Tool:
    async def _echo(args: dict, ctx: object) -> str:
        return output

    return Tool(name, name, run=_echo, is_read_only=read_only)


def _registry(*tools: Tool) -> ToolRegistry:
    reg = ToolRegistry()
    for t in tools:
        reg.register(t)
    return reg


def _call(name: str, **arguments) -> ToolCall:
    return ToolCall(id=f"call-{name}", name=name, arguments=arguments)


def _collecting_wire() -> tuple[Wire, list]:
    events: list = []
    wire = Wire()
    wire.sink = events.extend
    return wire, events


async def _run(call: ToolCall, ctx: ToolContext, state: RuntimeState, reg: ToolRegistry):
    wire, events = _collecting_wire()
    block = await execute_one_tool_call(call, ctx, state, reg, wire)
    return block, events


# ---- partition_tool_calls -------------------------------------------------


def test_partition_tool_calls_groups_consecutive_read_only() -> None:
    reg = _registry(_tool("read_file", read_only=True), _tool("file_write"))
    calls = [_call("read_file"), _call("read_file"), _call("file_write"), _call("read_file")]
    groups = partition_tool_calls(calls, reg)
    assert [g[0].name for g in groups] == ["read_file", "file_write", "read_file"]
    assert [len(g) for g in groups] == [2, 1, 1]


def test_partition_tool_calls_all_read_only_single_group() -> None:
    reg = _registry(_tool("read_file", read_only=True))
    calls = [_call("read_file") for _ in range(3)]
    groups = partition_tool_calls(calls, reg)
    assert len(groups) == 1
    assert len(groups[0]) == 3


def test_partition_tool_calls_unknown_tool_serial() -> None:
    reg = _registry(_tool("read_file", read_only=True))
    calls = [_call("read_file"), _call("unknown_tool")]
    groups = partition_tool_calls(calls, reg)
    assert [len(g) for g in groups] == [1, 1]


# ---- execute_one_tool_call：allow / deny ----------------------------------


async def test_execute_one_tool_call_allow_success(tmp_path) -> None:
    reg = _registry(_tool("echo", output="ok"))
    block, events = await _run(_call("echo"), ToolContext(cwd=tmp_path), RuntimeState(), reg)
    assert block["role"] == "tool_result"
    assert block["is_error"] is False
    assert block["content"] == "ok"
    assert block["tool_call_id"] == "call-echo"
    # The tool layer must emit the ToolCallStarted display event (the basis for the
    # frontend's tool_call line)
    assert any(isinstance(e, ToolCallStarted) and e.name == "echo" for e in events)


async def test_execute_one_tool_call_bash_confirmation_sends_command_preview(tmp_path) -> None:
    """ask-mode bash: CommandPreview must be emitted before confirmation (the basis for the
    frontend's command line)."""
    reg = _registry(_tool("bash"))
    state = RuntimeState(asker=_async_true)
    wire, events = _collecting_wire()
    block = await execute_one_tool_call(
        _call("bash", command="touch a.txt"), ToolContext(cwd=tmp_path), state, reg, wire
    )
    assert block["is_error"] is False
    assert any(isinstance(e, CommandPreview) and e.command == "touch a.txt" for e in events)


async def test_execute_one_tool_call_edit_confirmation_sends_diff_preview(tmp_path) -> None:
    """ask-mode file_edit: DiffPreview must be emitted before confirmation (the basis for
    the frontend's diff rendering)."""
    p = tmp_path / "a.txt"
    p.write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    ctx.read_state.record(p, "hello\n")
    reg = _registry(_tool("file_edit"))
    state = RuntimeState(asker=_async_true)
    wire, events = _collecting_wire()
    block = await execute_one_tool_call(
        _call("file_edit", file_path="a.txt", old_string="hello", new_string="hi"),
        ctx,
        state,
        reg,
        wire,
    )
    assert block["is_error"] is False
    assert any(isinstance(e, DiffPreview) and e.path == "a.txt" and "hi" in e.new for e in events)


async def test_execute_one_tool_call_edit_passes_diff_in_confirm_detail(tmp_path) -> None:
    """ask-mode file_edit: the confirmation request must carry the diff in ``detail`` so
    the user sees the actual change instead of approving blindly."""
    p = tmp_path / "a.txt"
    p.write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    ctx.read_state.record(p, "hello\n")
    reg = _registry(_tool("file_edit"))
    requests: list = []
    state = RuntimeState(asker=_recording_asker_factory(requests))
    wire, _ = _collecting_wire()
    block = await execute_one_tool_call(
        _call("file_edit", file_path="a.txt", old_string="hello", new_string="hi"),
        ctx,
        state,
        reg,
        wire,
    )
    assert block["is_error"] is False
    assert len(requests) == 1
    assert requests[0]["type"] == "confirm"
    assert "-hello" in requests[0]["detail"]
    assert "+hi" in requests[0]["detail"]


def test_truncate_diff_caps_line_count() -> None:
    from agent_code.coding_agent.core.tools.execution import _truncate_diff

    diff = "\n".join(f"line {i}" for i in range(50))
    out = _truncate_diff(diff, max_lines=30)
    assert "line 29" in out
    assert "line 30" not in out
    assert "20 lines omitted" in out

    assert _truncate_diff("short\n", max_lines=30) == "short\n"


async def test_edit_confirm_detail_is_plain_text_without_rich_markup(tmp_path) -> None:
    """The ask-prompt body renders the diff as plain text, so no [red]/[green] wrappers
    leak into the REPL Live area."""
    p = tmp_path / "a.txt"
    p.write_text("hello\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    ctx.read_state.record(p, "hello\n")
    reg = _registry(_tool("file_edit"))
    requests: list = []
    state = RuntimeState(asker=_recording_asker_factory(requests))
    wire, _ = _collecting_wire()
    await execute_one_tool_call(
        _call("file_edit", file_path="a.txt", old_string="hello", new_string="hi"),
        ctx,
        state,
        reg,
        wire,
    )
    assert len(requests) == 1
    assert "[red]" not in requests[0]["detail"]
    assert "[green]" not in requests[0]["detail"]
    assert "-hello" in requests[0]["detail"]
    assert "+hi" in requests[0]["detail"]


async def test_execute_one_tool_call_denies_dangerous_bash(tmp_path) -> None:
    reg = _registry(_tool("bash"))
    block, _ = await _run(
        _call("bash", command="rm -rf /"), ToolContext(cwd=tmp_path), RuntimeState(), reg
    )
    assert block["is_error"] is True
    assert "Dangerous command blocked" in block["content"]


# ---- execute_one_tool_call: file-write preflight ----------------------------


async def test_execute_one_tool_call_file_edit_requires_read_first(tmp_path) -> None:
    (tmp_path / "a.txt").write_text("hello", encoding="utf-8")
    reg = _registry(_tool("file_edit"))
    block, _ = await _run(
        _call("file_edit", file_path="a.txt", old_string="hello", new_string="hi"),
        ToolContext(cwd=tmp_path),
        RuntimeState(),
        reg,
    )
    assert block["is_error"] is True
    assert "error: file has not been read yet" in block["content"]


async def test_execute_one_tool_call_edit_rejected_by_user(tmp_path) -> None:
    p = tmp_path / "a.txt"
    p.write_text("hello", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path)
    ctx.read_state.record(p, "hello")  # mark as read to skip the read-before-edit check
    reg = _registry(_tool("file_edit"))
    state = RuntimeState(asker=_async_false)  # reject every confirm
    block, _ = await _run(
        _call("file_edit", file_path="a.txt", old_string="hello", new_string="hi"),
        ctx,
        state,
        reg,
    )
    assert block["is_error"] is True
    assert "error: edit rejected by user" in block["content"]


# ---- execute_one_tool_call: ask dispatch -----------------------------------


async def test_execute_one_tool_call_bash_rejected_by_user(tmp_path) -> None:
    reg = _registry(_tool("bash"))
    state = RuntimeState(asker=_async_false)
    block, _ = await _run(_call("bash", command="touch a.txt"), ToolContext(cwd=tmp_path), state, reg)
    assert block["is_error"] is True
    assert "error: command rejected by user" in block["content"]


async def test_execute_one_tool_call_ask_user_question_intercepted(tmp_path) -> None:
    reg = _registry()
    state = RuntimeState(asker=_async_one)  # pick item 1 (choice requests return an index)
    block, _ = await _run(
        _call("ask_user_question", prompt="Pick one", options=["Option A", "Option B"]),
        ToolContext(cwd=tmp_path),
        state,
        reg,
    )
    assert block["is_error"] is False
    assert "User selected:" in block["content"]
    assert "Option A" in block["content"]


# ---- approve_plan ----------------------------------------------------------


async def test_approve_plan_approves_and_switches_mode() -> None:
    state = RuntimeState(permission_mode="plan", asker=_async_true)
    assert await approve_plan(state, "plan text") is True
    assert state.permission_mode == "default"


async def test_approve_plan_rejects_keeps_mode() -> None:
    state = RuntimeState(permission_mode="plan", asker=_async_false)
    assert await approve_plan(state, "plan text") is False
    assert state.permission_mode == "plan"


# ---- fullAccess mode --------------------------------------------------------


async def test_full_access_allows_bash_even_dangerous_patterns(tmp_path) -> None:
    """fullAccess bypasses the dangerous-command deny list: the mode is an explicit
    blanket approval, so even rm -rf runs without prompting."""
    reg = _registry(_tool("bash"))
    block, _ = await _run(
        _call("bash", command="rm -rf /tmp/x"),
        ToolContext(cwd=tmp_path),
        RuntimeState(permission_mode="fullAccess"),
        reg,
    )
    assert block["is_error"] is False


async def test_full_access_allows_file_write_without_confirmation(tmp_path) -> None:
    reg = _registry(_tool("file_write"))
    state = RuntimeState(permission_mode="fullAccess")
    # No asker injected: a confirmation attempt would go through the typer fallback and
    # fail on the null stdin -- reaching "ok" proves no ask happened.
    block, _ = await _run(
        _call("file_write", file_path="new.txt", content="hi"),
        ToolContext(cwd=tmp_path),
        state,
        reg,
    )
    assert block["is_error"] is False
    assert block["content"] == "ok"


async def test_full_access_still_asks_ask_user_question(tmp_path) -> None:
    """ask_user_question's ask is the interaction itself, not a gate: even fullAccess
    routes it through the confirmation UI."""
    reg = _registry()
    state = RuntimeState(permission_mode="fullAccess", asker=_async_one)
    block, _ = await _run(
        _call("ask_user_question", prompt="Pick one", options=["A", "B"]),
        ToolContext(cwd=tmp_path),
        state,
        reg,
    )
    assert block["is_error"] is False
    assert "User selected" in block["content"]
    assert '"A"' in block["content"]


def test_cycle_permission_mode_includes_full_access() -> None:
    state = RuntimeState(permission_mode="plan")
    assert state.cycle_permission_mode() == "fullAccess"
    assert state.cycle_permission_mode() == "default"  # wraps around


def test_state_setters_notify_preference_persistence_only_on_change() -> None:
    state = RuntimeState()
    calls: list[tuple[str, str]] = []
    state.on_preferences_changed = lambda: calls.append((state.permission_mode, state.model))

    state.set_permission_mode("plan")
    state.set_permission_mode("plan")
    state.set_model("mock-model")
    state.set_model("mock-model")

    assert calls == [("plan", "mock-1"), ("plan", "mock-model")]


async def test_execute_plan_boundary_calls_skips_other_tools(tmp_path) -> None:
    reg = _registry(
        _tool("read_file", read_only=True),
        _tool("exit_plan_mode", output="approved"),
    )
    state = RuntimeState(permission_mode="plan", asker=_async_true)
    wire, _ = _collecting_wire()
    calls = [_call("read_file"), _call("exit_plan_mode", plan_summary="my plan")]
    blocks = await execute_plan_boundary_calls(calls, ToolContext(cwd=tmp_path), state, reg, wire)
    assert blocks is not None
    # Same-turn tools other than exit_plan_mode are skipped and get an error block
    assert blocks[0]["is_error"] is True
    assert "Skipped because exit_plan_mode" in blocks[0]["content"]
    # exit_plan_mode itself runs; approval switches the mode back to default
    assert blocks[1]["content"] == "approved"
    assert state.permission_mode == "default"


async def test_execute_one_tool_call_short_circuits_when_abort_event_is_set(tmp_path) -> None:
    """When abort_event is set during confirmation of tool 1, tool 1 is marked as
    interrupted and subsequent tools in the batch are skipped without prompting or running."""
    ran: list[str] = []
    prompts: list[dict] = []

    def make_tracked(name: str) -> Tool:
        async def _record(args: dict, ctx: object) -> str:
            ran.append(name)
            return "ok"

        return Tool(name, name, run=_record)

    reg = _registry(make_tracked("bash"), make_tracked("file_write"))

    async def aborting_asker(request):
        prompts.append(request)
        state.abort_event.set()
        return False

    state = RuntimeState(asker=aborting_asker)
    ctx = ToolContext(cwd=tmp_path, state=state)
    wire, events = _collecting_wire()

    b1 = await execute_one_tool_call(_call("bash", command="touch 1"), ctx, state, reg, wire)
    b2 = await execute_one_tool_call(
        _call("file_write", file_path="a.txt", content="hi"), ctx, state, reg, wire
    )

    assert b1["is_error"] is True
    assert "interrupted by user" in b1["content"]
    assert b2["is_error"] is True
    assert "interrupted by user" in b2["content"]
    assert ran == []
    assert len(prompts) == 1


# ---- failure containment: one broken call must not end the run ---------------


async def test_execute_one_tool_call_reports_a_tool_crash_as_an_error_result(tmp_path) -> None:
    async def _boom(args: dict, ctx: object) -> str:
        raise ValueError("int() argument must be a string")

    reg = _registry(Tool("cron_create", "cron_create", run=_boom))
    block, events = await _run(
        _call("cron_create", every_seconds="soon"), ToolContext(cwd=tmp_path), RuntimeState(), reg
    )
    assert block["role"] == "tool_result"
    assert block["is_error"] is True
    assert "tool raised ValueError" in block["content"]
    assert "int() argument must be a string" in block["content"]
    assert block["tool_call_id"] == "call-cron_create"
    assert any(isinstance(e, ToolCallCompleted) and e.is_error for e in events)


async def test_execute_one_tool_call_reports_a_pipeline_crash_as_an_error_result(
    tmp_path, monkeypatch
) -> None:
    """A crash before the tool runs (here: the permission layer) is contained too."""

    def _explode(request):
        raise RuntimeError("permission layer is broken")

    monkeypatch.setattr(tool_execution, "decide_permission", _explode)
    reg = _registry(_tool("echo", output="ok"))
    block, _ = await _run(_call("echo"), ToolContext(cwd=tmp_path), RuntimeState(), reg)
    assert block["is_error"] is True
    assert "tool raised RuntimeError" in block["content"]


async def test_tool_crash_message_is_truncated(tmp_path) -> None:
    async def _boom(args: dict, ctx: object) -> str:
        raise ValueError("x" * 10_000)

    reg = _registry(Tool("echo", "echo", run=_boom))
    block, _ = await _run(_call("echo"), ToolContext(cwd=tmp_path), RuntimeState(), reg)
    assert "chars elided" in block["content"]


async def test_parallel_batch_keeps_sibling_results_when_one_tool_crashes(tmp_path) -> None:
    ran: list[str] = []

    async def _ok(args: dict, ctx: object) -> str:
        ran.append("ok")
        return "fine"

    async def _boom(args: dict, ctx: object) -> str:
        ran.append("boom")
        raise KeyError("missing")

    reg = _registry(Tool("a", "a", run=_ok, is_read_only=True), Tool("b", "b", run=_boom, is_read_only=True))
    calls = [_call("a"), _call("b"), _call("a")]
    ctx = ToolContext(cwd=tmp_path)
    state = RuntimeState()
    wire, _ = _collecting_wire()

    blocks = []
    for batch in partition_tool_calls(calls, reg):
        blocks.extend(
            await asyncio.gather(*(execute_one_tool_call(c, ctx, state, reg, wire) for c in batch))
        )

    assert [b["is_error"] for b in blocks] == [False, True, False]
    assert blocks[0]["content"] == "fine"
    assert blocks[2]["content"] == "fine"
    assert "tool raised KeyError" in blocks[1]["content"]
    assert ran.count("ok") == 2


# ---- argument validation -----------------------------------------------------


async def test_execute_one_tool_call_rejects_arguments_that_fail_the_schema(tmp_path) -> None:
    ran: list[str] = []

    async def _record(args: dict, ctx: object) -> str:
        ran.append("ran")
        return "ok"

    tool = Tool(
        "cron_create",
        "cron_create",
        run=_record,
        parameters={
            "type": "object",
            "properties": {"slash": {"type": "string"}, "every_seconds": {"type": "integer"}},
            "required": ["slash", "every_seconds"],
        },
    )
    reg = _registry(tool)
    block, _ = await _run(
        _call("cron_create", slash="/help", every_seconds="soon"),
        ToolContext(cwd=tmp_path),
        RuntimeState(),
        reg,
    )
    assert block["is_error"] is True
    assert "every_seconds: expected integer, got string" in block["content"]
    assert ran == []  # the tool never ran


async def test_execute_one_tool_call_reports_a_missing_required_argument(tmp_path) -> None:
    tool = Tool(
        "read_file",
        "read_file",
        run=_tool("read_file").run,
        is_read_only=True,
        parameters={
            "type": "object",
            "properties": {"path": {"type": "string"}},
            "required": ["path"],
        },
    )
    block, _ = await _run(
        _call("read_file"), ToolContext(cwd=tmp_path), RuntimeState(), _registry(tool)
    )
    assert block["is_error"] is True
    assert "missing required property 'path'" in block["content"]


async def test_execute_one_tool_call_reports_malformed_argument_text(tmp_path) -> None:
    """A call whose argument JSON never parsed must say so, not 'missing argument'."""
    ran: list[str] = []

    async def _record(args: dict, ctx: object) -> str:
        ran.append("ran")
        return "ok"

    reg = _registry(
        Tool(
            "read_file",
            "read_file",
            run=_record,
            is_read_only=True,
            parameters={
                "type": "object",
                "properties": {"path": {"type": "string"}},
                "required": ["path"],
            },
        )
    )
    call = ToolCall(
        id="call-1",
        name="read_file",
        arguments={},
        arguments_error='Unterminated string\n\nReceived arguments:\n{"path": "a',
    )
    block, _ = await _run(call, ToolContext(cwd=tmp_path), RuntimeState(), reg)
    assert block["is_error"] is True
    assert "Invalid arguments for tool" in block["content"]
    assert '{"path": "a' in block["content"]
    assert "missing required property" not in block["content"]
    assert ran == []


async def test_execute_one_tool_call_does_not_validate_an_unknown_tool(tmp_path) -> None:
    """An unregistered tool keeps its 'unknown tool' result from the registry."""
    block, _ = await _run(
        _call("not_registered"), ToolContext(cwd=tmp_path), RuntimeState(), _registry()
    )
    assert block["is_error"] is True
    assert "unknown tool" in block["content"]


# ---- truncated (max_tokens) tool calls ---------------------------------------


def test_fail_truncated_tool_calls_skips_every_call_without_running_it() -> None:
    wire, events = _collecting_wire()
    blocks = fail_truncated_tool_calls(
        [_call("file_write", file_path="a.txt", content="half"), _call("bash", command="rm x")],
        wire,
    )
    assert len(blocks) == 2
    for block in blocks:
        assert block["is_error"] is True
        assert "output token limit" in block["content"]
        assert "Re-issue the tool call with complete arguments" in block["content"]
    # Each call still gets a start/complete pair so the UI shows it as skipped, not pending.
    assert len([e for e in events if isinstance(e, ToolCallStarted)]) == 2
    assert [e.outcome for e in events if isinstance(e, ToolCallCompleted)] == ["skipped", "skipped"]
