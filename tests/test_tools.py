"""Regression tests for the tools/ package refactor: lock down the assembled registry and
the public API."""

from __future__ import annotations

from pathlib import Path

from agent_code.coding_agent import ToolContext, ToolRegistry, default_tools
from agent_code.coding_agent.core.shell import decode_subprocess_output
from agent_code.llm import ToolCall

EXPECTED_TOOLS = {
    "read_file",
    "list_files",
    "glob",
    "grep",
    "file_write",
    "file_edit",
    "bash",
    "ask_user_question",
    "memory_write",
    "memory_recall",
    "cron_create",
    "cron_list",
    "cron_cancel",
    "todo_write",
    "enter_plan_mode",
    "exit_plan_mode",
    "web_fetch",
    "web_search",
    "subagent",
}


def test_default_tools_registers_expected_tool_set() -> None:
    registry = default_tools()
    names = {t.name for t in registry.list()}
    assert names == EXPECTED_TOOLS
    assert len(registry.list()) == len(EXPECTED_TOOLS)


def test_default_tools_schemas_are_complete() -> None:
    registry = default_tools()
    for tool in registry.list():
        assert tool.description, f"{tool.name} is missing description"
        assert tool.parameters.get("type") == "object", tool.name


def test_public_api_importable() -> None:
    from agent_code.coding_agent import Tool, ToolFunc, ToolRegistry, default_tools  # noqa: F401

    assert Tool is not None


async def test_tool_registry_run_unknown_tool() -> None:
    registry = ToolRegistry()
    result = await registry.run(
        ToolCall(id="1", name="nope", arguments={}),
        ToolContext(cwd=Path()),
    )
    assert result.is_error
    assert "unknown tool" in result.content


def test_imports_have_no_circular_dependency() -> None:
    import agent_code.agent
    import agent_code.cli
    import agent_code.coding_agent
    import agent_code.llm
    import agent_code.presentation

    assert agent_code.agent is not None
    assert agent_code.cli is not None
    assert agent_code.coding_agent.default_slash_registry is not None
    assert agent_code.coding_agent.default_tools is not None
    assert agent_code.llm is not None
    assert agent_code.presentation is not None


# ---- subprocess output decoding (Windows GBK regression) --------------------


def test_decode_subprocess_output_prefers_utf8() -> None:
    # UTF-8 CJK must round-trip as-is, not be decoded with the system encoding (GBK).
    assert decode_subprocess_output("中文输出".encode("utf-8")) == "中文输出"


def test_decode_subprocess_output_falls_back_to_system_encoding(monkeypatch) -> None:
    # System commands (dir etc.) emit GBK on Chinese Windows: fall back instead of crashing.
    import agent_code.coding_agent.core.shell as sr

    monkeypatch.setattr(sr.locale, "getpreferredencoding", lambda *a: "gbk")
    assert decode_subprocess_output("中文".encode("gbk")) == "中文"


def test_decode_subprocess_output_replaces_indecodable_bytes() -> None:
    # When neither encoding works, fall back to replacement characters; never raise
    # UnicodeDecodeError.
    out = decode_subprocess_output(b"\x94\x94\xff")
    assert isinstance(out, str)


def test_decode_subprocess_output_handles_empty() -> None:
    assert decode_subprocess_output(None) == ""
    assert decode_subprocess_output(b"") == ""


# ---- reading/editing GBK source files (common on Chinese Windows) -----------


def test_read_text_file_decodes_gbk_source(tmp_path) -> None:
    from agent_code.coding_agent.core.filesystem import read_text_file

    p = tmp_path / "src.py"
    # newline="" stops Windows turning \n into \r\n so the assertions stay stable.
    p.write_text("# 中文注释\n", encoding="gbk", newline="")

    text, encoding = read_text_file(p)

    assert text == "# 中文注释\n"
    assert encoding == "gb18030"


async def test_file_edit_preserves_gbk_encoding(tmp_path) -> None:
    """A GBK source file must stay GBK after an edit; it must not be silently rewritten as UTF-8."""
    from agent_code.coding_agent.core.filesystem import read_text_file
    from agent_code.coding_agent.core.tools.edit import file_edit

    p = tmp_path / "src.py"
    p.write_text("# 中文注释\nprint(1)\n", encoding="gbk", newline="")
    ctx = ToolContext(cwd=tmp_path)
    ctx.read_state.record(p, read_text_file(p)[0])

    out = await file_edit(
        {"file_path": "src.py", "old_string": "print(1)", "new_string": "print(2)"},
        ctx,
    )

    assert "Edited" in out
    # The CJK text is preserved and still decodes strictly as GBK (so the write-back did
    # not switch to UTF-8).
    assert p.read_bytes().decode("gbk") == "# 中文注释\nprint(2)\n"


async def test_read_file_tool_reads_gbk_without_mojibake(tmp_path) -> None:
    from agent_code.coding_agent.core.filesystem import SkipPolicy
    from agent_code.coding_agent.core.tools.read import read_file

    p = tmp_path / "notes.md"
    p.write_text("中文内容\n", encoding="gbk", newline="")
    ctx = ToolContext(cwd=tmp_path, skip_policy=SkipPolicy())

    assert await read_file({"path": "notes.md"}, ctx) == "中文内容\n"


async def test_read_file_offset_limit_numbers_lines(tmp_path) -> None:
    from agent_code.coding_agent.core.filesystem import SkipPolicy
    from agent_code.coding_agent.core.tools.read import read_file

    p = tmp_path / "lines.txt"
    p.write_text("\n".join(f"line {i}" for i in range(1, 11)) + "\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path, skip_policy=SkipPolicy())

    out = await read_file({"path": "lines.txt", "offset": 4, "limit": 3}, ctx)
    assert out == "4\tline 4\n5\tline 5\n6\tline 6"


async def test_read_file_offset_allows_file_over_whole_file_cap(tmp_path) -> None:
    from agent_code.coding_agent.core.filesystem import SkipPolicy
    from agent_code.coding_agent.core.tools.read import read_file

    p = tmp_path / "big.txt"
    p.write_text("x" * 50 + "\n" + ("data\n" * 60000), encoding="utf-8")  # > 256 KiB
    ctx = ToolContext(cwd=tmp_path, skip_policy=SkipPolicy())

    out = await read_file({"path": "big.txt", "offset": 1, "limit": 2}, ctx)
    assert out.split("\n")[0] == "1\t" + "x" * 50
    assert out.split("\n")[1] == "2\tdata"


async def test_read_file_offset_rejects_bad_values(tmp_path) -> None:
    from agent_code.coding_agent.core.filesystem import SkipPolicy
    from agent_code.coding_agent.core.tools.read import read_file

    p = tmp_path / "lines.txt"
    p.write_text("a\nb\nc\n", encoding="utf-8")
    ctx = ToolContext(cwd=tmp_path, skip_policy=SkipPolicy())

    assert (
        await read_file({"path": "lines.txt", "offset": 0}, ctx)
        == "error: offset must be >= 1 (1-indexed)"
    )
    assert (
        await read_file({"path": "lines.txt", "offset": "x"}, ctx)
        == "error: offset/limit must be integers"
    )
    assert await read_file({"path": "lines.txt", "offset": 99}, ctx) == ""


async def test_read_file_ranged_read_refuses_files_over_upper_bound(tmp_path, monkeypatch) -> None:
    from agent_code.coding_agent.core.filesystem import SkipPolicy
    from agent_code.coding_agent.core.tools import read as read_module
    from agent_code.coding_agent.core.tools.read import read_file

    p = tmp_path / "big.txt"
    p.write_text("a\nb\nc\n", encoding="utf-8")
    monkeypatch.setattr(read_module, "RANGED_READ_MAX_BYTES", 5)
    ctx = ToolContext(cwd=tmp_path, skip_policy=SkipPolicy())

    out = await read_file({"path": "big.txt", "offset": 1, "limit": 2}, ctx)
    assert out.startswith("error: file too large for a ranged read")


# ---- generalized tool pipeline (run_tool_call, hooks, metadata) --------------


async def test_run_tool_call_validates_before_hooks_and_records_duration_and_updates() -> None:
    import asyncio
    from typing import Any

    from agent_code.agent import (
        AfterToolCallContext,
        AfterToolCallResult,
        BeforeToolCallContext,
        BeforeToolCallResult,
        Tool,
        run_tool_call,
    )
    from agent_code.llm import TokenUsage, ToolCall, ToolResult

    hook_calls: list[str] = []
    updates: list[str] = []
    tool_usage = TokenUsage(input_tokens=3, output_tokens=7)

    async def _run_echo(args: dict[str, Any], _ctx: ToolContext, on_update: Any = None) -> ToolResult:
        if on_update is not None:
            on_update("partial-step")
        await asyncio.sleep(0.01)
        return ToolResult(
            content=f"echo:{args['value']}",
            details={"value": args["value"]},
            structured_content={"value": args["value"]},
            usage=tool_usage,
        )

    echo_tool = Tool(
        name="echo",
        description="Echo value",
        run=_run_echo,
        is_read_only=True,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
        output_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )
    assert echo_tool.execution_mode == "parallel"

    async def _before(ctx: BeforeToolCallContext, _sig: Any = None) -> BeforeToolCallResult | None:
        hook_calls.append(f"before:{ctx.tool_call.id}")
        if ctx.args.get("value") == "blocked":
            return BeforeToolCallResult(block=True, reason="blocked by policy", terminate=True)
        return None

    async def _after(ctx: AfterToolCallContext, _sig: Any = None) -> AfterToolCallResult | None:
        hook_calls.append(f"after:{ctx.tool_call.id}")
        return None

    def _on_update(partial: ToolResult | str) -> None:
        updates.append(partial.content if isinstance(partial, ToolResult) else str(partial))

    # 1. Valid call runs before -> execute -> after, records duration_ms, details, usage, structured_content
    ok_outcome = await run_tool_call(
        ToolCall(id="c1", name="echo", arguments={"value": "hello"}),
        tools=[echo_tool],
        before_tool_call=_before,
        after_tool_call=_after,
        on_update=_on_update,
    )
    assert not ok_outcome.is_error
    assert ok_outcome.result.content == "echo:hello"
    assert ok_outcome.result.details == {"value": "hello"}
    assert ok_outcome.result.structured_content == {"value": "hello"}
    assert ok_outcome.result.usage == tool_usage
    assert ok_outcome.duration_ms is not None and ok_outcome.duration_ms >= 5.0
    assert updates == ["partial-step"]

    # 2. Schema validation failure happens BEFORE before_tool_call hook
    bad_outcome = await run_tool_call(
        ToolCall(id="c2", name="echo", arguments={"value": 123}),
        tools=[echo_tool],
        before_tool_call=_before,
        after_tool_call=_after,
    )
    assert bad_outcome.is_error
    assert bad_outcome.duration_ms is None

    # 3. Unknown tool failure happens BEFORE before_tool_call hook
    missing_outcome = await run_tool_call(
        ToolCall(id="c3", name="missing", arguments={}),
        tools=[echo_tool],
        before_tool_call=_before,
        after_tool_call=_after,
    )
    assert missing_outcome.is_error
    assert "unknown tool" in missing_outcome.result.content

    # 4. Blocked call in before_tool_call skips execution and after_tool_call
    blocked_outcome = await run_tool_call(
        ToolCall(id="c4", name="echo", arguments={"value": "blocked"}),
        tools=[echo_tool],
        before_tool_call=_before,
        after_tool_call=_after,
    )
    assert blocked_outcome.is_error
    assert blocked_outcome.result.content == "blocked by policy"
    assert blocked_outcome.result.terminate is True
    assert blocked_outcome.duration_ms is None

    # c2 (invalid args) and c3 (unknown tool) never reached hooks; c4 skipped after_tool_call
    assert hook_calls == ["before:c1", "after:c1", "before:c4"]


async def test_hook_raising_type_error_is_not_reinvoked() -> None:
    """A TypeError raised *inside* a hook must propagate, not be mistaken for arity."""
    from typing import Any

    from agent_code.agent import Tool, run_tool_call
    from agent_code.llm import ToolCall, ToolResult

    calls: list[str] = []

    async def _run(args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(content="ok")

    async def _before(ctx: Any, _sig: Any = None) -> None:
        calls.append(ctx.tool_call.id)
        raise TypeError("boom inside hook")

    tool = Tool(
        name="echo",
        description="Echo",
        run=_run,
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )
    outcome = await run_tool_call(
        ToolCall(id="c1", name="echo", arguments={"value": "x"}),
        tools=[tool],
        before_tool_call=_before,
    )
    assert outcome.is_error
    assert "boom inside hook" in outcome.result.content
    assert calls == ["c1"]


async def test_pending_async_update_is_cancelled_with_the_tool_call() -> None:
    """A tool cancelled mid-flight must cancel and await its pending update tasks."""
    import asyncio
    from typing import Any

    import pytest

    from agent_code.agent import Tool, run_tool_call
    from agent_code.llm import ToolCall, ToolResult

    started = asyncio.Event()
    cancelled = asyncio.Event()

    async def _update(_partial: Any) -> None:
        started.set()
        try:
            await asyncio.sleep(10)
        except asyncio.CancelledError:
            cancelled.set()
            raise

    async def _run(args: dict[str, Any], _ctx: Any, on_update: Any = None) -> ToolResult:
        assert on_update is not None
        on_update("progress")
        await started.wait()
        raise asyncio.CancelledError

    tool = Tool(
        name="slow",
        description="Slow",
        run=_run,
        parameters={"type": "object", "properties": {}},
    )
    with pytest.raises(asyncio.CancelledError):
        await run_tool_call(
            ToolCall(id="c1", name="slow", arguments={}),
            tools=[tool],
            on_update=_update,
        )
    assert cancelled.is_set()


async def test_run_tool_call_prepare_arguments_and_after_tool_call_overrides() -> None:
    from typing import Any

    from agent_code.agent import AfterToolCallResult, Tool, run_tool_call
    from agent_code.llm import ToolCall, ToolResult

    async def _run_tool(args: dict[str, Any], _ctx: Any) -> ToolResult:
        return ToolResult(
            content=f"v={args['value']}",
            details={"orig": True},
            structured_content={"value": args["value"]},
        )

    tool = Tool(
        name="norm",
        description="Normalize args",
        run=_run_tool,
        prepare_arguments=lambda raw: {"value": str(raw.get("raw_val", ""))},
        parameters={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
        output_schema={
            "type": "object",
            "properties": {"value": {"type": "string"}},
            "required": ["value"],
        },
    )

    # Replacing content without structured_content drops structured_content
    outcome_dropped = await run_tool_call(
        ToolCall(id="1", name="norm", arguments={"raw_val": 42}),
        tools=[tool],
        after_tool_call=lambda _ctx, _sig=None: AfterToolCallResult(content="redacted"),
    )
    assert outcome_dropped.result.content == "redacted"
    assert outcome_dropped.result.structured_content is None
    assert outcome_dropped.result.details == {"orig": True}

    # Replacing both content and structured_content keeps the new structured_content
    outcome_both = await run_tool_call(
        ToolCall(id="2", name="norm", arguments={"raw_val": 42}),
        tools=[tool],
        after_tool_call=lambda _ctx, _sig=None: AfterToolCallResult(
            content="redacted",
            structured_content={"value": "redacted"},
            terminate=True,
        ),
    )
    assert outcome_both.result.structured_content == {"value": "redacted"}
    assert outcome_both.result.terminate is True
