"""Tests for subagent definitions, delegation tool, execution isolation, and policies."""

from __future__ import annotations

import copy
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

from agent_code.coding_agent import (
    BUILTIN_SUBAGENTS,
    RuntimeState,
    Session,
    SlashContext,
    SubagentManager,
    SubagentRequest,
    ToolContext,
    build_system_prompt,
    default_tools,
    dispatch_slash,
    load_subagent_definitions,
    run_agent,
)
from agent_code.coding_agent.core import permissions
from agent_code.llm import (
    ModelResponse,
    ModelStreamEvent,
    ProtocolConstraints,
    TokenUsage,
    ToolCall,
    make_tool_use_block,
    text_from_message,
)
from agent_code.llm.base import ModelRequestAborted
from agent_code.presentation import (
    ToolCallCompleted,
    ToolCallProgress,
    ToolCallStarted,
    Wire,
    format_tool_call,
)


class _ScriptedProvider:
    """Test provider that records requests and returns responses from a script callback."""

    constraints = ProtocolConstraints(provider="mock")

    def __init__(
        self,
        script: Callable[[int, list[dict[str, Any]], list[str], str | None], ModelResponse],
    ) -> None:
        self.script = script
        self.calls: list[dict[str, Any]] = []

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()
        index = len(self.calls)
        tool_names = [tool.name for tool in (tools or [])]
        self.calls.append(
            {
                "messages": copy.deepcopy(messages),
                "tools": tool_names,
                "system": system,
            }
        )
        response = self.script(index, messages, tool_names, system)
        if response.text:
            yield ModelStreamEvent(type="text_delta", text=response.text)
        yield ModelStreamEvent(type="completed", response=response)


def _tool_response(call_id: str, name: str, arguments: dict[str, Any]) -> ModelResponse:
    call = ToolCall(id=call_id, name=name, arguments=arguments)
    return ModelResponse(
        tool_calls=[call],
        assistant_content=[make_tool_use_block(call)],
        usage=TokenUsage(input_tokens=20, output_tokens=10),
    )


def _text_response(text: str) -> ModelResponse:
    return ModelResponse(
        text=text,
        usage=TokenUsage(input_tokens=20, output_tokens=10),
    )


def _collecting_wire() -> tuple[Wire, list[Any]]:
    wire = Wire()
    events: list[Any] = []
    wire.sink = events.extend
    return wire, events


def _write_agent(directory: Path, filename: str, content: str) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    (directory / filename).write_text(content, encoding="utf-8")


# ---- definitions and loading ------------------------------------------------


def test_builtin_subagents_include_general_explore_and_plan() -> None:
    defs = {definition.name: definition for definition in BUILTIN_SUBAGENTS}
    assert {"general-purpose", "explore", "plan"} <= set(defs)

    general = defs["general-purpose"]
    assert general.tools is None

    explore = defs["explore"]
    assert explore.tools is not None
    assert "read_file" in explore.tools
    assert "grep" in explore.tools
    assert "file_write" not in explore.tools
    assert "bash" not in explore.tools
    assert "subagent" not in explore.tools


def test_load_custom_subagent_from_frontmatter_and_skip_invalid(tmp_path: Path) -> None:
    agents_dir = tmp_path / ".agent" / "agents"
    _write_agent(
        agents_dir,
        "reviewer.md",
        "---\n"
        "name: code-reviewer\n"
        "description: Reviews code changes for bugs\n"
        "tools:\n"
        "  - read_file\n"
        "  - grep\n"
        "max_steps: 12\n"
        "---\n"
        "You are a careful code reviewer. Report concrete bugs.\n",
    )
    _write_agent(
        agents_dir,
        "broken.md",
        "---\nname: bad name!\ndescription: invalid\n---\nbody\n",
    )

    definitions = load_subagent_definitions(tmp_path)

    assert "code-reviewer" in definitions
    reviewer = definitions["code-reviewer"]
    assert reviewer.description == "Reviews code changes for bugs"
    assert reviewer.tools == ("read_file", "grep")
    assert reviewer.max_steps == 12
    assert "careful code reviewer" in reviewer.system_prompt
    assert "broken" not in definitions
    assert {"general-purpose", "explore", "plan"} <= set(definitions)


def test_custom_agent_max_steps_is_clamped(tmp_path: Path) -> None:
    from agent_code.coding_agent.core.subagent_defs import MAX_CUSTOM_SUBAGENT_STEPS

    _write_agent(
        tmp_path / ".agent" / "agents",
        "runaway.md",
        "---\ndescription: Runs forever\nmax_steps: 1000000\n---\nbody\n",
    )

    definitions = load_subagent_definitions(tmp_path)

    assert definitions["runaway"].max_steps == MAX_CUSTOM_SUBAGENT_STEPS


def test_custom_agent_directories_override_lower_priority(tmp_path: Path) -> None:
    _write_agent(
        tmp_path / ".claude" / "agents",
        "explore.md",
        "---\ndescription: Claude explore\n---\nClaude body\n",
    )
    _write_agent(
        tmp_path / ".agent" / "agents",
        "explore.md",
        "---\ndescription: Agent explore\n---\nAgent body\n",
    )

    definitions = load_subagent_definitions(tmp_path)

    assert definitions["explore"].description == "Agent explore"
    assert definitions["explore"].system_prompt == "Agent body"


def test_system_prompt_lists_available_subagents(tmp_path: Path) -> None:
    _write_agent(
        tmp_path / ".agent" / "agents",
        "helper.md",
        "---\ndescription: Helps with focused checks\n---\nHelper body\n",
    )

    prompt = build_system_prompt(tmp_path)

    assert "<available-subagents>" in prompt
    assert "- general-purpose:" in prompt
    assert "- explore:" in prompt
    assert "- helper: Helps with focused checks" in prompt
    assert "available-subagents" not in build_system_prompt(tmp_path, include_subagents=False)


def test_agents_slash_lists_builtin_and_custom_types(tmp_path: Path) -> None:
    _write_agent(
        tmp_path / ".agent" / "agents",
        "helper.md",
        "---\ndescription: Helps with focused checks\n---\nHelper body\n",
    )
    result = dispatch_slash(
        "/agents",
        SlashContext(
            cwd=tmp_path,
            permission_mode="default",
            model="mock",
            provider="mock",
            session_id=None,
        ),
    )

    assert result.handled is True
    assert "general-purpose" in result.message
    assert "explore" in result.message
    assert "helper [custom]" in result.message
    assert "Helps with focused checks" in result.message


# ---- tool registration and permissions --------------------------------------


def test_subagent_tool_registered_and_allowed_in_every_mode() -> None:
    tools = {tool.name: tool for tool in default_tools().list()}
    assert "subagent" in tools
    assert tools["subagent"].is_read_only is False

    for mode in ("default", "plan", "fullAccess"):
        decision = permissions.decide_permission(
            permissions.PermissionRequest(
                tool_name="subagent",
                args={},
                mode=mode,
                cwd=Path(),
            )
        )
        assert decision.behavior == "allow", mode


async def test_subagent_tool_without_runner_returns_error(tmp_path: Path) -> None:
    tools = default_tools()
    result = await tools.run(
        ToolCall(id="call-1", name="subagent", arguments={"prompt": "do work"}),
        ToolContext(cwd=tmp_path),
    )
    assert result.is_error
    assert "not available" in result.content


def test_subagent_tool_call_label_uses_description() -> None:
    label = format_tool_call(
        "subagent",
        "{'description': 'Inspect notes', 'prompt': 'Inspect notes.txt'}",
        "ok",
        '{"description": "Inspect notes", "prompt": "Inspect notes.txt"}',
    )
    assert label == "✓ subagent · Inspect notes"


async def test_unknown_subagent_type_lists_available_types(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda *_: _text_response("should not run"))
    state = RuntimeState(permission_mode="default")
    manager = SubagentManager(
        provider=provider,
        tools=default_tools(),
        state=state,
        cwd=tmp_path,
        wire=Wire(),
    )
    result = await manager.run(
        SubagentRequest(description="bad", prompt="task", subagent_type="missing-type"),
        ToolContext(cwd=tmp_path, state=state),
    )

    assert result.is_error
    assert "unknown subagent_type 'missing-type'" in result.content
    assert "general-purpose" in result.content
    assert provider.calls == []


# ---- end-to-end execution ---------------------------------------------------


async def test_subagent_runs_isolated_context_and_reports_progress(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("alpha\nbeta\n", encoding="utf-8")

    def script(
        index: int,
        messages: list[dict[str, Any]],
        tool_names: list[str],
        system: str | None,
    ) -> ModelResponse:
        if index == 0:
            assert "subagent" in tool_names
            return _tool_response(
                "parent-call-1",
                "subagent",
                {
                    "description": "Inspect notes",
                    "prompt": "Inspect notes.txt and report the first two lines.",
                    "subagent_type": "explore",
                },
            )
        if index == 1:
            assert "read_file" in tool_names
            assert "file_write" not in tool_names
            assert "subagent" not in tool_names
            assert system is not None and "read-only exploration subagent" in system
            child_text = " ".join(str(message) for message in messages)
            assert "Inspect notes.txt" in child_text
            assert "PARENT-ONLY-CONTEXT" not in child_text
            return _tool_response("child-call-1", "read_file", {"path": "notes.txt"})
        if index == 2:
            assert "subagent" not in tool_names
            child_results = " ".join(str(message) for message in messages)
            assert "alpha" in child_results and "beta" in child_results
            return _text_response("Found alpha and beta in notes.txt")
        assert index == 3
        assert "subagent" in tool_names
        return _text_response("Parent finished: delegated successfully.")

    provider = _ScriptedProvider(script)
    wire, events = _collecting_wire()
    session = Session.create(tmp_path)
    state = RuntimeState(permission_mode="default", model="mock", provider="mock")

    result = await run_agent(
        "PARENT-ONLY-CONTEXT: please delegate inspection",
        provider,
        default_tools(),
        state=state,
        cwd=tmp_path,
        session=session,
        wire=wire,
    )

    assert len(provider.calls) == 4
    assert result.final == "Parent finished: delegated successfully."

    # Only the final report enters the parent conversation/session, not child internals.
    assert text_from_message(result.messages[-1]) == "Parent finished: delegated successfully."
    tool_messages = [
        msg for msg in result.messages if msg.get("role") == "tool_result"
    ]
    assert len(tool_messages) == 1
    assert tool_messages[0]["content"] == "Found alpha and beta in notes.txt"
    serialized = repr(session.history)
    assert "child-call-1" not in serialized
    assert "Found alpha and beta in notes.txt" in serialized

    # Parent wire sees the delegated tool and progress, never the child's tool calls.
    assert any(
        isinstance(event, ToolCallStarted) and event.name == "subagent" for event in events
    )
    progress = [event for event in events if isinstance(event, ToolCallProgress)]
    assert progress
    assert any("read_file" in event.text for event in progress)
    assert not any(
        isinstance(event, ToolCallStarted) and event.name == "read_file" for event in events
    )
    completed = [
        event
        for event in events
        if isinstance(event, ToolCallCompleted) and event.name == "subagent"
    ]
    assert len(completed) == 1
    assert completed[0].result == "Found alpha and beta in notes.txt"


async def test_subagent_cannot_spawn_nested_subagents(tmp_path: Path) -> None:
    def script(
        index: int,
        messages: list[dict[str, Any]],
        tool_names: list[str],
        system: str | None,
    ) -> ModelResponse:
        if index == 0:
            return _tool_response(
                "p1",
                "subagent",
                {"description": "Nested attempt", "prompt": "Try to delegate again"},
            )
        if index == 1:
            assert "subagent" not in tool_names
            return _tool_response("c1", "subagent", {"prompt": "should fail"})
        if index == 2:
            assert "subagent" not in tool_names
            assert "unknown tool: subagent" in " ".join(str(message) for message in messages)
            return _text_response("Nested call blocked.")
        return _text_response("done")

    provider = _ScriptedProvider(script)
    state = RuntimeState(permission_mode="default")
    result = await run_agent(
        "delegate",
        provider,
        default_tools(),
        state=state,
        cwd=tmp_path,
        wire=Wire(),
    )

    assert result.final == "done"
    assert len(provider.calls) == 4
    tool_messages = [msg for msg in result.messages if msg.get("role") == "tool_result"]
    assert tool_messages[0]["content"] == "Nested call blocked."


async def test_subagent_respects_permission_mode_for_nested_tools(tmp_path: Path) -> None:
    def script(
        index: int,
        messages: list[dict[str, Any]],
        tool_names: list[str],
        system: str | None,
    ) -> ModelResponse:
        if index == 0:
            assert "file_write" in tool_names
            return _tool_response(
                "c1",
                "file_write",
                {"file_path": "new.txt", "content": "should not be written"},
            )
        assert "plan mode" in " ".join(str(message) for message in messages)
        return _text_response("Write denied by plan mode.")

    provider = _ScriptedProvider(script)
    state = RuntimeState(permission_mode="plan")
    manager = SubagentManager(
        provider=provider,
        tools=default_tools(),
        state=state,
        cwd=tmp_path,
        wire=Wire(),
    )
    result = await manager.run(
        SubagentRequest(
            description="Attempt write",
            prompt="Write new.txt",
            subagent_type="general-purpose",
        ),
        ToolContext(cwd=tmp_path, state=state),
    )

    assert not result.is_error
    assert result.content == "Write denied by plan mode."
    assert not (tmp_path / "new.txt").exists()
    assert len(provider.calls) == 2


async def test_custom_subagent_uses_configured_tool_restriction(tmp_path: Path) -> None:
    _write_agent(
        tmp_path / ".agent" / "agents",
        "reader.md",
        "---\n"
        "description: Reads one file\n"
        "tools: [read_file]\n"
        "---\n"
        "You only read files.\n",
    )

    def script(
        index: int,
        messages: list[dict[str, Any]],
        tool_names: list[str],
        system: str | None,
    ) -> ModelResponse:
        assert tool_names == ["read_file"]
        assert system is not None and "You only read files." in system
        return _text_response("Custom reader finished.")

    provider = _ScriptedProvider(script)
    state = RuntimeState(permission_mode="default")
    manager = SubagentManager(
        provider=provider,
        tools=default_tools(),
        state=state,
        cwd=tmp_path,
        wire=Wire(),
    )
    result = await manager.run(
        SubagentRequest(
            description="Read a file",
            prompt="Read notes",
            subagent_type="reader",
        ),
        ToolContext(cwd=tmp_path, state=state),
    )

    assert not result.is_error
    assert result.content == "Custom reader finished."
    assert result.agent_type == "reader"
    assert result.steps == 1


async def test_subagent_stops_at_max_steps_and_returns_error(tmp_path: Path) -> None:
    (tmp_path / "notes.txt").write_text("alpha\n", encoding="utf-8")

    def script(
        index: int,
        messages: list[dict[str, Any]],
        tool_names: list[str],
        system: str | None,
    ) -> ModelResponse:
        return _tool_response(f"c{index}", "read_file", {"path": "notes.txt"})

    provider = _ScriptedProvider(script)
    state = RuntimeState(permission_mode="default")
    manager = SubagentManager(
        provider=provider,
        tools=default_tools(),
        state=state,
        cwd=tmp_path,
        wire=Wire(),
        max_steps=1,
    )
    result = await manager.run(
        SubagentRequest(description="Loop", prompt="Keep reading", subagent_type="explore"),
        ToolContext(cwd=tmp_path, state=state),
    )

    assert result.is_error
    assert "max steps (1)" in result.content
    assert result.tool_calls == 1
    assert len(provider.calls) == 1


async def test_subagent_aborts_with_parent_signal(tmp_path: Path) -> None:
    provider = _ScriptedProvider(lambda *_: _text_response("should not run"))
    abort_event = threading.Event()
    abort_event.set()
    state = RuntimeState(permission_mode="default", abort_event=abort_event)
    manager = SubagentManager(
        provider=provider,
        tools=default_tools(),
        state=state,
        cwd=tmp_path,
        wire=Wire(),
    )
    result = await manager.run(
        SubagentRequest(description="Abort", prompt="task", subagent_type="explore"),
        ToolContext(cwd=tmp_path, state=state),
    )

    assert result.is_error
    assert "interrupted" in result.content
    assert provider.calls == []
