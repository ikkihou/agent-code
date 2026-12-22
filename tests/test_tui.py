"""Tests for the Textual frontend.

The pure logic (chunk rendering, completion, the transcript state machine) is tested
without a live app; the headless ``run_test`` pilot exercises the real app wiring
(compose -> submit -> commit to the log).
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from pathlib import Path
from typing import cast

from textual.driver import Driver
from textual.events import MouseDown, MouseEvent, MouseMove, MouseUp
from textual.geometry import Offset
from textual.selection import Selection
from textual.widgets import Collapsible, OptionList, Static

from agent_code.coding_agent import AgentSession, RuntimeState, SlashContext, default_slash_registry
from agent_code.coding_agent.modes.interactive.app import AgentApp
from agent_code.coding_agent.modes.interactive.chrome.status import (
    ContextView,
    StatusInfoView,
    StatusView,
    render_status,
    render_status_info,
)
from agent_code.coding_agent.modes.interactive.input.completer import CompletionSource
from agent_code.coding_agent.modes.interactive.input.prompt import PromptInput
from agent_code.coding_agent.modes.interactive.layout import BLOCK_GUTTER
from agent_code.coding_agent.modes.interactive.transcript.block_log import BlockLog
from agent_code.coding_agent.modes.interactive.transcript.blocks import (
    ExplorationBlock,
    StepBlock,
    TextBlock,
    ThinkingBlock,
    ToolCallBlock,
)
from agent_code.coding_agent.modes.interactive.transcript.presenter import TranscriptView
from agent_code.presentation import (
    OutputChunk,
    TextDelta,
    ThinkingItem,
    ToolCallCompleted,
    ToolCallItem,
    ToolCallStarted,
    TranscriptItem,
    TranscriptSink,
    TurnEnded,
    TurnStarted,
    WireEvent,
    chunk_to_text,
    format_step_title,
    render_user_prompt,
)

# ---- render ----------------------------------------------------------------


def test_chunk_to_text_pads_full_width_prompt() -> None:
    chunk = render_user_prompt("hello")
    text = chunk_to_text(chunk, width=40)

    lines = text.plain.split("\n")
    body = next(line for line in lines if "❯ hello" in line)
    line = " ❯ hello"
    assert body == line + " " * (40 - len(line))
    # Blank echo rows above and below pad to the full width too, giving the prompt height.
    assert text.plain.startswith(" " * 40 + "\n")
    assert text.plain.endswith(" " * 40 + "\n")


def test_chunk_to_text_plain_passthrough() -> None:
    text = chunk_to_text(OutputChunk("plain\n"))
    assert text.plain == "plain\n"


def test_render_status_shows_mode_model_and_context() -> None:
    info_view = StatusInfoView(permission_mode="plan", model="mock", provider="mock")
    info = render_status_info(info_view).plain
    assert "plan" in info
    assert "mock" in info
    cwd = Path("/tmp/project")
    status = render_status(StatusView(info=info_view, cwd=cwd)).plain
    assert str(cwd) in status


# ---- completion ------------------------------------------------------------


def test_completion_slash_suggestions() -> None:
    source = CompletionSource(default_slash_registry())
    suggestions, replace_len = source.suggestions("/he")

    assert [s.insert for s in suggestions] == ["/help"]
    assert replace_len == len("/he")


def test_completion_mention_suggestions(tmp_path: Path) -> None:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("x\n", encoding="utf-8")

    source = CompletionSource(cwd=tmp_path)
    suggestions, replace_len = source.suggestions("read @main")

    assert [s.insert for s in suggestions] == ["src/main.py"]
    assert replace_len == len("@main")


def test_completion_no_suggestions_for_plain_text(tmp_path: Path) -> None:
    source = CompletionSource(default_slash_registry(), tmp_path)
    assert source.suggestions("plain words here") == ([], 0)


# ---- transcript state machine ----------------------------------------------


def test_transcript_emits_one_item_per_tool_call() -> None:
    sink = TranscriptSink()
    items = sink.handle_batch(
        [
            TurnStarted(),
            ToolCallStarted(call_id="1", name="bash", args_preview="{}"),
            ToolCallCompleted(call_id="1", name="bash"),
            ToolCallStarted(call_id="2", name="bash", args_preview="{}"),
            ToolCallCompleted(call_id="2", name="bash"),
            TurnEnded(),
        ]
    )

    assert [type(item).__name__ for item in items] == ["ToolCallItem", "ToolCallItem"]
    tool_items = [item for item in items if isinstance(item, ToolCallItem)]
    assert all(item.name == "bash" and item.status == "ok" for item in tool_items)


def test_transcript_commits_prose_before_the_tool_that_followed_it() -> None:
    sink = TranscriptSink()
    assert sink.handle_batch([TurnStarted(), TextDelta("Let me check.")]) == []

    second = sink.handle_batch(
        [
            ToolCallStarted(call_id="1", name="read_file", args_preview="{}"),
            ToolCallCompleted(call_id="1", name="read_file"),
        ]
    )

    assert [type(item).__name__ for item in second] == ["OutputChunk", "ToolCallItem"]
    prose = second[0]
    assert isinstance(prose, OutputChunk)
    assert prose.text == "Let me check.\n\n"
    assert second[1] == ToolCallItem(name="read_file", args_preview="{}", status="ok")


# ---- headless app ----------------------------------------------------------


def _make_app(
    tmp_path: Path,
    *,
    initial_output: OutputChunk | str = "",
    initial_transcript: list[TranscriptItem] | None = None,
    on_transcript: Callable[[TranscriptItem], None] | None = None,
) -> AgentApp:
    state = RuntimeState(permission_mode="default", model="mock", provider="mock")
    registry = default_slash_registry()

    def make_ctx() -> SlashContext:
        return SlashContext(
            cwd=tmp_path,
            permission_mode=state.permission_mode,
            model=state.model,
            provider=state.provider,
            session_id=None,
            state=state,
            registry=registry,
            context_window=0,
        )

    async def _noop_turn(line: str, wire: object) -> None:
        pass

    agent_session = AgentSession(
        state,
        run_turn=_noop_turn,
        make_slash_context=make_ctx,
        initial_transcript=initial_transcript,
        on_transcript=on_transcript,
        slash_registry=registry,
        cwd=tmp_path,
    )
    return AgentApp(agent_session, initial_output=initial_output)


def _log_text(app: AgentApp) -> str:
    return app.query_one(BlockLog).plain_text()


def _transcript(app: AgentApp) -> TranscriptView:
    view = app.session_presenter.transcript_view
    assert view is not None
    return view


def test_app_opens_slash_completion_menu(tmp_path: Path) -> None:
    """Typing a slash prefix shows the completion menu; Tab accepts the suggestion.

    Regression: the Changed handler was misnamed (on_prompt_input_changed instead of
    on_text_area_changed, the name Textual derives from TextArea.Changed), so the menu
    never opened at all.
    """

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"/he")
            await pilot.pause()
            completion = app.query_one("#completion", OptionList)
            assert completion.display is True
            assert app.completion_controller is not None
            assert app.completion_controller.suggestions[0].insert == "/help"

            await pilot.press("tab")
            await pilot.pause()
            assert app.prompt_input.text == "/help"
            assert completion.display is False

    asyncio.run(run())


def test_app_accepts_completion_with_enter(tmp_path: Path) -> None:
    """With the menu open, Enter accepts the highlighted suggestion instead of
    submitting the half-typed command."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"/he")
            await pilot.pause()
            assert app.query_one("#completion", OptionList).display is True

            await pilot.press("enter")
            await pilot.pause()
            assert app.prompt_input.text == "/help"

    asyncio.run(run())


def test_app_submits_slash_command(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"/help")
            await pilot.press("enter")
            await pilot.pause()
            assert "Available commands" in _log_text(app)
            assert "/model" in _log_text(app)

    asyncio.run(run())


def test_app_echoes_user_prompt(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"hello")
            await pilot.press("enter")
            await pilot.pause()
            assert " hello" in _log_text(app)

    asyncio.run(run())


def test_app_tab_accepts_slash_completion_and_closes_menu(tmp_path: Path) -> None:
    """Tab closes the menu instead of reopening a one-row list of the accepted command."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press("/")
            await pilot.pause()
            menu = app.query_one("#completion", OptionList)
            assert menu.display is True
            assert app.completion_controller is not None
            expected = app.completion_controller.suggestions[0].insert

            await pilot.press("tab")
            await pilot.pause()
            assert app.prompt_input.text == expected
            assert menu.display is False

    asyncio.run(run())


def test_app_tab_does_not_move_focus_from_prompt(tmp_path: Path) -> None:
    """Regression: pressing Tab in the prompt should not move focus to another widget."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            assert prompt.has_focus

            # With no completion menu open, Tab must stay in the prompt input.
            await pilot.press(*"hello")
            await pilot.press("tab")
            await pilot.pause()
            assert prompt.has_focus
            assert app.focused is prompt

            # Focus should still be in the prompt after typing more text.
            await pilot.press(*" world")
            await pilot.pause()
            assert prompt.text == "hello world"
            assert prompt.has_focus

    asyncio.run(run())


def test_app_shift_tab_cycles_permission_mode(tmp_path: Path) -> None:
    """Regression: Screen's shift+tab -> focus_previous shadowed the app binding.

    The app binding must be priority so shift+tab cycles the mode instead of moving
    focus.
    """

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            assert app.agent_session.state.permission_mode == "default"
            assert prompt.has_class("mode-default")
            await pilot.press("shift+tab")
            await pilot.pause()
            assert app.agent_session.state.permission_mode == "plan"
            assert prompt.has_class("mode-plan")
            await pilot.press("shift+tab")
            await pilot.pause()
            assert app.agent_session.state.permission_mode == "fullAccess"
            assert prompt.has_class("mode-full")

    asyncio.run(run())


def test_app_does_not_reappend_replayed_history(tmp_path: Path) -> None:
    """The banner and resumed transcript are drawn, not written back to the sidecar.

    Regression: on_mount used to route initial chunks through the live commit path,
    which appended the banner + entire history to the transcript on every resume.
    """

    async def run() -> None:
        persisted: list[TranscriptItem] = []
        app = _make_app(
            tmp_path,
            initial_output=OutputChunk("BANNER\n"),
            initial_transcript=[OutputChunk("old line\n")],
            on_transcript=persisted.append,
        )
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert persisted == []
            text = _log_text(app)
            assert "BANNER" in text
            assert "old line" in text

    asyncio.run(run())


def test_app_replays_history_at_the_log_width(tmp_path: Path) -> None:
    """Resume replay must use the laid-out log width, not the 80-column fallback."""

    async def run() -> None:
        app = _make_app(
            tmp_path,
            initial_transcript=[render_user_prompt("hello")],
        )
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            width = log.content_width()
            assert width > 80
            assert "hello" in log.plain_text()
            prompt_lines = [line for line in log.plain_text().splitlines() if "hello" in line]
            assert prompt_lines
            # The prompt bar is padded to the log width at commit time.
            assert len(prompt_lines[0]) >= width

    asyncio.run(run())


def test_committed_blocks_keep_a_two_cell_gutter(tmp_path: Path) -> None:
    """Every block type is inset on both sides by the log gutter.

    The CSS margin and ``interactive.layout.BLOCK_GUTTER`` (subtracted before wrapping) must
    agree, otherwise prose wraps at a column wider than the block.
    """

    async def run() -> None:
        items: list[TranscriptItem] = [
            OutputChunk("hello\n"),
            ThinkingItem("pondered the problem"),
            ToolCallItem(name="bash", args_preview='{"command": "ls"}', status="ok"),
        ]
        app = _make_app(tmp_path, initial_transcript=items)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.pause()
            log = app.query_one(BlockLog)
            left = log.content_region.x
            assert len(log.children) == 2
            for block in log.children:
                assert block.region.x == left + BLOCK_GUTTER
                assert block.size.width == log.content_width()

    asyncio.run(run())


def test_app_persists_live_chunks(tmp_path: Path) -> None:
    """Only live output is appended to the transcript, and it still is."""

    async def run() -> None:
        persisted: list[TranscriptItem] = []
        app = _make_app(tmp_path, on_transcript=persisted.append)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"hello")
            await pilot.press("enter")
            await pilot.pause()
            texts = [item.text for item in persisted if isinstance(item, OutputChunk)]
            assert any(" hello" in text for text in texts)

    asyncio.run(run())


def test_app_replays_structured_items_as_collapsibles(tmp_path: Path) -> None:
    """A structured resume transcript mounts thinking/tool blocks, not flattened text."""

    async def run() -> None:
        items: list[TranscriptItem] = [
            OutputChunk("intro\n"),
            ThinkingItem("pondered the problem"),
            ToolCallItem(
                name="bash",
                args_preview='{"command": "ls"}',
                status="ok",
                args_full='{"command": "ls"}',
                result="a.txt",
            ),
        ]
        app = _make_app(tmp_path, initial_transcript=items)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            assert app.query_one(StepBlock).collapsed is True
            assert app.query_one(ThinkingBlock).collapsed is False
            assert app.query_one(ToolCallBlock).collapsed is False
            assert "intro" in _log_text(app)

    asyncio.run(run())


# ---- block-log selection ---------------------------------------------------


def _send_mouse(
    app: AgentApp,
    event_cls: type[MouseEvent],
    x: int,
    y: int,
    *,
    delta_y: int = 0,
    button: int = 0,
) -> None:
    """Post a mouse event at screen coordinates, like a real drag gesture."""
    widget, _ = app.screen.get_widget_at(x, y)
    app.mouse_position = Offset(x, y)
    app.screen._forward_event(
        event_cls(
            widget,
            x,
            y,
            0,
            delta_y,
            button,
            False,
            False,
            False,
            screen_x=x,
            screen_y=y,
        )
    )


def test_block_log_selects_text(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            _transcript(app).append_chunk(OutputChunk("hello world\nsecond line\n"))
            await pilot.pause()
            block = app.query_one(TextBlock)

            app.screen.selections = {block: Selection.from_offsets(Offset(0, 0), Offset(5, 0))}
            await pilot.pause()

            assert app.screen.get_selected_text() == "hello"

    asyncio.run(run())


def test_block_log_selects_across_lines(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            _transcript(app).append_chunk(OutputChunk("hello world\nsecond line\n"))
            await pilot.pause()
            block = app.query_one(TextBlock)

            app.screen.selections = {block: Selection.from_offsets(Offset(6, 0), Offset(6, 1))}
            await pilot.pause()

            assert app.screen.get_selected_text() == "world\nsecond"

    asyncio.run(run())


def test_block_selection_handles_wrapped_lines(tmp_path: Path) -> None:
    """Wrapped visual rows share one logical line; selection offsets map to logical text."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(30, 20)) as pilot:
            await pilot.pause()
            paragraph = (
                "当前分支 master（与 origin/master 同步），工作区有 9 个已修改文件 "
                "+ 1 个未跟踪目录，未暂存。\n"
            )
            _transcript(app).append_chunk(OutputChunk(paragraph))
            await pilot.pause()
            block = app.query_one(TextBlock)
            assert block.size.height >= 3  # the paragraph wrapped onto multiple rows
            line = paragraph.splitlines()[0]

            row1_widget, row1 = app.screen.get_widget_and_offset_at(
                block.region.x + 1, block.region.y + 1
            )
            assert row1_widget is block and row1 is not None and row1.y == 0
            app.screen.selections = {block: Selection(row1, None)}
            await pilot.pause()
            assert app.screen.get_selected_text() == line[row1.x :]

            row2_widget, row2 = app.screen.get_widget_and_offset_at(
                block.region.x + 1, block.region.y + 2
            )
            assert row2_widget is block and row2 is not None and row2.y == 0
            result = block.get_selection(Selection.from_offsets(row1, row2))
            assert result is not None
            assert result[0] == line[row1.x : row2.x]

            # A selection past the last logical line clamps instead of raising.
            assert block.get_selection(Selection(Offset(0, block.size.height), None)) is not None

    asyncio.run(run())


def test_text_block_reports_selection_text(tmp_path: Path) -> None:
    """A Static text block extracts the text under the selection (copy support)."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            _transcript(app).append_chunk(OutputChunk("hello world\nsecond line\n"))
            await pilot.pause()
            block = app.query_one(TextBlock)

            result = block.get_selection(Selection.from_offsets(Offset(0, 0), Offset(5, 0)))
            assert result is not None
            assert result[0] == "hello"

    asyncio.run(run())


def test_selection_highlight_is_readable(tmp_path: Path) -> None:
    """Foreground must differ from background, or selected text is invisible."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            style = app.screen.get_component_rich_style("screen--selection")
            assert style.color != style.bgcolor

    asyncio.run(run())


def test_ctrl_c_copies_the_selection_instead_of_quitting(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            _transcript(app).append_chunk(OutputChunk("hello world\nsecond line\n"))
            await pilot.pause()
            block = app.query_one(TextBlock)
            app.screen.selections = {block: Selection.from_offsets(Offset(0, 0), Offset(5, 0))}
            await pilot.pause()

            app.action_abort_or_quit()

            assert app.clipboard == "hello"
            assert app.screen.get_selected_text() is None
            assert app.is_running

    asyncio.run(run())


def test_step_block_title_is_selectable(tmp_path: Path) -> None:
    """StepBlock headers (and the text below them) can be drag-selected and copied."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            _transcript(app).append_step(ThinkingItem("pondered"))
            _transcript(app).append_chunk(OutputChunk("after step\n"))
            await pilot.pause()
            step = app.query_one(StepBlock)
            title = step._title
            block = app.query_one(TextBlock)
            assert title.allow_select is True

            # Skip the one-cell title padding and the collapse glyph, starting on "1".
            x = title.region.x + 3
            y = title.region.y
            _send_mouse(app, MouseDown, x, y, button=1)
            bx = block.region.x + 3
            by = block.region.y + 1
            _send_mouse(app, MouseMove, bx, by, delta_y=by - y, button=1)
            await pilot.pause()
            assert app.screen.get_selected_text() == "1 thought\nafter step"
            _send_mouse(app, MouseUp, bx, by, button=1)
            await pilot.pause()

            assert step.collapsed is True
            await pilot.click(title, offset=(2, 0))
            await pilot.pause()
            assert step.collapsed is False

    asyncio.run(run())


def test_drag_selection_auto_scroll_down_keeps_range_valid(tmp_path: Path) -> None:
    """Regression: dragging to the bottom edge auto-scrolls and copies lines in order."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(60, 15)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            lines = [f"line {index} alpha beta gamma" for index in range(6)]
            for line in lines:
                _transcript(app).append_chunk(OutputChunk(line + "\n"))
            await pilot.pause()
            await pilot.pause()
            blocks = list(log.query(TextBlock))
            log.scroll_to(y=0, animate=False)
            await pilot.pause()
            assert log.max_scroll_y > 0

            x = blocks[0].region.x + 1
            y = blocks[0].region.y
            bottom_y = log.region.bottom - 1
            _send_mouse(app, MouseDown, x, y, button=1)
            _send_mouse(app, MouseMove, x, bottom_y, delta_y=bottom_y - y, button=1)
            for _ in range(50):
                await pilot.pause(0.02)
                if log.scroll_y >= log.max_scroll_y:
                    break
            await pilot.pause(0.02)
            _send_mouse(app, MouseUp, x, bottom_y, button=1)
            await pilot.pause()

            assert log.scroll_y == log.max_scroll_y
            expected = "\n".join([lines[0][1:], *lines[1:]])
            assert app.screen.get_selected_text() == expected

    asyncio.run(run())


def test_drag_selection_auto_scroll_up_keeps_anchor(tmp_path: Path) -> None:
    """Regression: dragging to the top edge auto-scrolls without drifting the anchor."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(60, 15)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            lines = [f"line {index} alpha beta gamma" for index in range(6)]
            for line in lines:
                _transcript(app).append_chunk(OutputChunk(line + "\n"))
            await pilot.pause()
            await pilot.pause()
            blocks = list(log.query(TextBlock))
            assert log.scroll_y == log.max_scroll_y
            assert log.scroll_y > 0

            last = blocks[-1]
            x = last.region.x + 1
            y = last.region.y
            top_y = log.region.y
            _send_mouse(app, MouseDown, x, y, button=1)
            _send_mouse(app, MouseMove, x, top_y, delta_y=top_y - y, button=1)
            for _ in range(50):
                await pilot.pause(0.02)
                if log.scroll_y <= 0:
                    break
            await pilot.pause(0.02)
            _send_mouse(app, MouseUp, x, top_y, button=1)
            await pilot.pause()

            assert log.scroll_y == 0
            expected = "\n".join([lines[0][1:], *lines[1:-1], lines[-1][:1]])
            assert app.screen.get_selected_text() == expected

    asyncio.run(run())


# ---- foldable blocks -------------------------------------------------------


def test_app_renders_thinking_and_tool_blocks_expanded_inside_step(tmp_path: Path) -> None:
    """Thinking and tool blocks mount expanded inside the collapsed step; toggling works."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(ThinkingItem("pondering the answer"))
            app.session_presenter.commit_item(OutputChunk("the answer\n"))
            app.session_presenter.commit_item(
                ToolCallItem(name="bash", args_preview="{}", status="ok")
            )
            await pilot.pause()

            thinking = app.query_one(ThinkingBlock)
            tool = app.query_one(ToolCallBlock)
            assert thinking.collapsed is False
            assert tool.collapsed is False
            # The static text landed in between, in order.
            assert "the answer" in _log_text(app)

            thinking.collapsed = True
            tool.collapsed = True
            await pilot.pause()
            assert thinking.collapsed is True
            assert tool.collapsed is True

    asyncio.run(run())


def test_thinking_block_shows_duration_in_title(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(ThinkingItem("pondering", duration=2.3))
            await pilot.pause()
            assert app.query_one(ThinkingBlock).title == "Thought: 2.3s"

    asyncio.run(run())


def test_thinking_title_uses_milliseconds_under_a_second(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(ThinkingItem("pondering", duration=0.184))
            await pilot.pause()
            assert app.query_one(ThinkingBlock).title == "Thought: 184ms"

    asyncio.run(run())


def test_tool_title_summarizes_the_command_argument(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(
                ToolCallItem(
                    name="bash",
                    args_preview='{"command": "rg -n foo src"}',
                    status="ok",
                    args_full='{"command": "rg -n foo src"}',
                )
            )
            await pilot.pause()
            block = app.query_one(ToolCallBlock)
            assert block.title == "$ rg -n foo src"
            assert block.has_class("ok")

    asyncio.run(run())


def test_footer_aligns_context_usage_on_the_right() -> None:
    cwd = Path("/tmp/project")
    view = StatusView(
        info=StatusInfoView(permission_mode="default", model="mock", provider="anthropic"),
        cwd=cwd,
        context=ContextView(estimated_tokens=42_000, usage_ratio=0.42),
    )
    plain = render_status(view, width=80).plain
    assert plain.startswith(str(cwd))
    assert plain.endswith("42.0K (42%)")
    assert len(plain) == 80


def test_prompt_card_wraps_input_and_status_panel(tmp_path: Path) -> None:
    from textual.containers import Vertical

    from agent_code.coding_agent.modes.interactive.chrome.panels import StatusBar, StatusInfo

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            card = app.query_one("#prompt-card", Vertical)
            info = app.query_one(StatusInfo)
            prompt = app.query_one(PromptInput)
            status = app.query_one(StatusBar)
            assert card.styles.border_left[0] != ""
            assert card.styles.background.is_transparent is False
            assert card.styles.padding.top == 1
            assert info.styles.border_left[0] == ""
            assert info.styles.background.is_transparent is True
            assert prompt.styles.background.is_transparent is True
            assert prompt.parent is card
            assert info.parent is card
            assert "default · mock mock" in str(info.content)
            # Input and model line share the card content edge; cwd sits slightly left.
            assert prompt.content_region.x == info.content_region.x
            assert status.content_region.x < prompt.content_region.x

    asyncio.run(run())


def test_step_block_expands_into_thought_command_and_explored_rows(tmp_path: Path) -> None:
    """Expanded StepBlock internals match the reference transcript layout."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 34)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(
                ThinkingItem("inspect status\nsecond line", duration=1.6)
            )
            app.session_presenter.commit_item(
                ToolCallItem(
                    name="bash",
                    args_preview='{"command": "git status --short"}',
                    status="ok",
                    args_full='{"command": "git status --short"}',
                    result=" M a.py",
                )
            )
            for path in ("a.py", "b.py"):
                app.session_presenter.commit_item(
                    ToolCallItem(
                        name="read_file",
                        args_preview=f'{{"path": "{path}"}}',
                        status="ok",
                        args_full=f'{{"path": "{path}"}}',
                        result="...",
                    )
                )
            await pilot.pause()
            step = app.query_one(StepBlock)
            assert step.title == "1 command, 1 thought, 2 reads"
            assert step.collapsed is True
            step.collapsed = False
            await pilot.pause()

            thinking = app.query_one(ThinkingBlock)
            tool = app.query_one(ToolCallBlock)
            exploration = app.query_one(ExplorationBlock)
            assert thinking.title == "Thought: 1.6s"
            assert thinking.collapsed is False
            assert tool.title == "$ git status --short"
            assert tool.collapsed is False
            assert str(exploration.render()) == "→ Explored: 2 reads"

            thought_body = list(thinking.query(Static))[-1]
            thought_selection = thought_body.get_selection(Selection(Offset(0, 0), None))
            assert thought_selection is not None
            assert "inspect status\nsecond line" in thought_selection[0]
            tool_body = list(tool.query(Static))[-1]
            tool_selection = tool_body.get_selection(Selection(Offset(0, 0), None))
            assert tool_selection is not None
            assert tool_selection[0] == " M a.py"
            row = exploration.get_selection(Selection(Offset(0, 0), None))
            assert row is not None
            assert row[0] == "→ Explored: 2 reads"

    asyncio.run(run())


def test_step_block_header_is_a_padded_strip_and_items_have_rails(tmp_path: Path) -> None:
    """Step headers use a panel strip; expanded thought/command items hang off left rails."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(ThinkingItem("pondered"))
            await pilot.pause()
            step = app.query_one(StepBlock)
            title = step._title
            contents = step.query_one(Collapsible.Contents)
            thinking = app.query_one(ThinkingBlock)
            assert title.styles.padding.left == 1
            assert title.styles.padding.right == 1
            assert title.styles.padding.top == 0
            assert title.styles.padding.bottom == 0
            assert title.styles.background.is_transparent is True
            from textual.color import Color

            from agent_code.coding_agent.modes.interactive.theme import PALETTE

            assert title.styles.color == Color.parse(PALETTE.muted)
            await pilot.hover(title)
            await pilot.pause()
            assert title.styles.color == Color.parse(PALETTE.fg)
            assert title.styles.background.is_transparent is True
            assert contents.styles.border_left[0] == ""
            assert contents.styles.padding.top == 1
            assert thinking.styles.border_left[0] != ""
            assert thinking.styles.background.is_transparent
            thought_contents = thinking.query_one(Collapsible.Contents)
            assert thought_contents.styles.padding.top == 1

    asyncio.run(run())


def test_thinking_block_is_borderless_and_transparent(tmp_path: Path) -> None:
    """Thinking must not look like a boxed card: no border, no background fill."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(ThinkingItem("pondering", duration=1.0))
            await pilot.pause()
            block = app.query_one(ThinkingBlock)
            assert block.styles.border_top[0] == ""
            assert block.styles.background.is_transparent

    asyncio.run(run())


def test_block_log_puts_one_blank_row_between_blocks(tmp_path: Path) -> None:
    """Committed blocks are separated by a single gap; prompt echoes bring their own."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            _transcript(app).append_chunk(OutputChunk("one\n"))
            _transcript(app).append_step(ThinkingItem("ponder"))
            _transcript(app).append_step(ToolCallItem(name="bash", args_preview="{}", status="ok"))
            _transcript(app).append_chunk(OutputChunk("two\n"))
            _transcript(app).append_chunk(render_user_prompt("hello"))
            await pilot.pause()

            blocks = list(log.children)
            assert [block.has_class("gap") for block in blocks] == [
                False,  # first block: no leading blank
                False,  # prose already ends with a blank row
                True,  # step -> prose needs a separator
                False,  # prompt echo carries its own leading blanks
            ]
            # Verify the computed layout actually leaves one blank row between StepBlock
            # and the TextBlock that follows it (not clobbered by #log > .text margin).
            assert blocks[2].styles.margin.top == 1
            assert blocks[2].region.y == blocks[1].region.bottom + 1

    asyncio.run(run())


def test_code_block_keeps_one_blank_row_between_prose(tmp_path: Path) -> None:
    """Fenced code rendered as its own TextBlock must not add a second blank row."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            _transcript(app).append_chunk(OutputChunk("Here:\n\n", format="markdown"))
            _transcript(app).append_chunk(OutputChunk("```py\nx = 1\n```\n\n", format="markdown"))
            _transcript(app).append_chunk(OutputChunk("Done.\n", format="markdown"))
            await pilot.pause()

            blocks = [child for child in log.children if isinstance(child, TextBlock)]
            assert [block.region.y for block in blocks] == [0, 2, 4]
            assert all(block.size.height == 2 for block in blocks)

    asyncio.run(run())


def test_format_step_title_counts_categories() -> None:
    assert format_step_title() == "0 steps"
    assert format_step_title(commands=1) == "1 command"
    assert format_step_title(edits=2) == "2 edits"
    assert format_step_title(thoughts=1) == "1 thought"
    assert format_step_title(reads=1) == "1 read"
    assert format_step_title(tools=3) == "3 tools"
    assert (
        format_step_title(commands=5, thoughts=6, reads=5, tools=3)
        == "5 commands, 6 thoughts, 5 reads, 3 tools"
    )
    assert (
        format_step_title(commands=74, edits=16, thoughts=69, reads=34, tools=1)
        == "74 commands, 16 edits, 69 thoughts, 34 reads, 1 tool"
    )


def test_step_block_mounts_immediately_and_updates_counts_between_texts(
    tmp_path: Path,
) -> None:
    """Consecutive thinking/tool items between two texts share one live-updating StepBlock."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)

            # First item immediately mounts a collapsed StepBlock.
            app.session_presenter.commit_item(ThinkingItem("step 1 reasoning", duration=0.4))
            await pilot.pause()
            steps = list(log.query(StepBlock))
            assert len(steps) == 1
            assert steps[0].collapsed is True
            assert steps[0].title == "1 thought"

            # Subsequent tool calls and thinking before any text dynamically update the
            # same StepBlock in place.
            app.session_presenter.commit_item(
                ToolCallItem(name="bash", args_preview='{"command": "ls"}', status="ok")
            )
            await pilot.pause()
            assert len(log.query(StepBlock)) == 1
            assert steps[0].title == "1 command, 1 thought"

            app.session_presenter.commit_item(ThinkingItem("step 2 reasoning", duration=1.1))
            app.session_presenter.commit_item(
                ToolCallItem(name="read_file", args_preview='{"path": "a.py"}', status="ok")
            )
            app.session_presenter.commit_item(
                ToolCallItem(name="read_file", args_preview='{"path": "b.py"}', status="ok")
            )
            await pilot.pause()
            assert len(log.query(StepBlock)) == 1
            assert steps[0].title == "1 command, 2 thoughts, 2 reads"
            assert [type(w) for w in steps[0].step_widgets] == [
                ThinkingBlock,
                ToolCallBlock,
                ThinkingBlock,
                ExplorationBlock,
            ]
            assert len(steps[0].query(ThinkingBlock)) == 2
            assert len(steps[0].query(ToolCallBlock)) == 1
            exploration = steps[0].query_one(ExplorationBlock)
            assert exploration.read_count == 2
            assert str(exploration.render()) == "→ Explored: 2 reads"
            assert all(
                w.collapsed is False for w in steps[0].step_widgets if isinstance(w, Collapsible)
            )

            # Text closes the current StepBlock; the next tool call after text opens a new one.
            app.session_presenter.commit_item(
                OutputChunk("intermediate explanation\n\n", format="markdown")
            )
            app.session_presenter.commit_item(
                ToolCallItem(name="file_edit", args_preview='{"file_path": "a.py"}', status="ok")
            )
            await pilot.pause()
            steps = list(log.query(StepBlock))
            assert len(steps) == 2
            assert steps[0].title == "1 command, 2 thoughts, 2 reads"
            assert steps[1].title == "1 edit"
            assert [type(child) for child in log.children] == [
                StepBlock,
                TextBlock,
                StepBlock,
            ]

    asyncio.run(run())


def test_block_log_caps_mounted_widgets(tmp_path: Path) -> None:
    """Very long sessions must not keep an unbounded number of block widgets."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            log.MAX_BLOCKS = 3
            for index in range(6):
                _transcript(app).append_chunk(OutputChunk(f"line {index}\n"))
            await pilot.pause()
            await pilot.pause()
            assert len(log.children) <= 3

    asyncio.run(run())


# ---- hardware cursor (IME anchoring) ---------------------------------------


class _RecordingDriver:
    """Minimal driver stub that records the escape sequences written to it."""

    is_headless = False
    is_inline = False
    is_web = False

    def __init__(self) -> None:
        self.written: list[str] = []

    def write(self, data: str) -> None:
        self.written.append(data)

    def flush(self) -> None:
        pass


def test_focusing_the_prompt_shows_the_hardware_cursor(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            original = app._driver
            driver = _RecordingDriver()
            app._driver = cast(Driver, driver)
            try:
                prompt = app.query_one(PromptInput)

                app.query_one(BlockLog).focus()
                await pilot.pause()
                assert "\x1b[?25l" in driver.written

                prompt.focus()
                await pilot.pause()
                assert "\x1b[?25h" in driver.written
            finally:
                app._driver = original

    asyncio.run(run())


def test_terminal_cursor_adapter_is_a_no_op_when_headless(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            app.terminal.set_cursor_visible(True)  # headless driver: must not raise

    asyncio.run(run())


def test_terminal_cursor_tracks_the_prompt_caret(tmp_path: Path) -> None:
    """The IME window is anchored to ``App.cursor_position``, so it must follow typing."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 24)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)

            await pilot.press(*"abc")
            await pilot.pause()
            assert app.cursor_position == prompt.cursor_screen_offset

            await pilot.press("enter")
            await pilot.pause()
            assert app.cursor_position == prompt.cursor_screen_offset

    asyncio.run(run())


# ---- Phase 1 P0 fixes ------------------------------------------------------


def test_prompt_input_placeholders_oversized_paste_and_expands_on_submit(tmp_path: Path) -> None:
    """Oversized pastes insert a compact placeholder token in PromptInput, echo the
    placeholder in BlockLog, and expand to full text when dispatched to the worker."""
    from textual.events import Paste

    submitted_turns: list[str] = []

    async def _record_turn(line: str, wire: object) -> None:
        submitted_turns.append(line)

    async def run() -> None:
        app = _make_app(tmp_path)
        app.agent_session.run_turn = _record_turn
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            big_paste = "\n".join(f"line {i}" for i in range(40))
            prompt.post_message(Paste(big_paste))
            await pilot.pause()

            assert prompt.text == "[Pasted text #1 +40 lines]"

            await pilot.press("enter")
            await pilot.pause()
            assert "[Pasted text #1 +40 lines]" in _log_text(app)
            assert "line 39" not in _log_text(app)

    asyncio.run(run())
    assert submitted_turns and "line 39" in submitted_turns[0]


def test_prompt_input_placeholders_windows_cr_paste(tmp_path: Path) -> None:
    """Windows console bracketed pastes line-split with CR; they must still collapse."""
    from textual.events import Paste

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            big_paste = "\r".join(f"line {i}" for i in range(40))
            prompt.post_message(Paste(big_paste))
            await pilot.pause()

            assert prompt.text == "[Pasted text #1 +40 lines]"
            assert app.paste_cache.expand(prompt.text) == "\n".join(f"line {i}" for i in range(40))

            prompt.load_text("")
            prompt.post_message(Paste("first\r\nsecond"))
            await pilot.pause()
            assert prompt.text == "first\nsecond"

    asyncio.run(run())


def test_prompt_input_placeholders_oversized_clipboard_paste(tmp_path: Path) -> None:
    """Ctrl+V collapses oversized clipboard pastes just like bracketed paste events."""
    submitted_turns: list[str] = []

    async def _record_turn(line: str, wire: object) -> None:
        submitted_turns.append(line)

    async def run() -> None:
        app = _make_app(tmp_path)
        app.agent_session.run_turn = _record_turn
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            big_paste = "\n".join(f"line {i}" for i in range(40))
            app.copy_to_clipboard(big_paste)
            await pilot.press("ctrl+v")
            await pilot.pause()

            assert prompt.text == "[Pasted text #1 +40 lines]"
            assert "line 39" not in prompt.text

            await pilot.press("enter")
            await pilot.pause()
            assert "[Pasted text #1 +40 lines]" in _log_text(app)
            assert prompt.text == ""

            app.copy_to_clipboard("short\npaste")
            await pilot.press("ctrl+v")
            await pilot.pause()
            assert prompt.text == "short\npaste"

    asyncio.run(run())
    assert submitted_turns and "line 39" in submitted_turns[0]


def test_prompt_input_placeholders_unbracketed_key_stream_paste(tmp_path: Path) -> None:
    """ConPTY/Windows terminals may deliver paste as a stream of key events, not Paste.

    Feed raw terminal bytes through Textual's xterm parser so the test exercises the
    same Key-event path used when bracketed-paste markers are stripped.
    """
    from textual._xterm_parser import XTermParser

    async def run() -> None:
        for separator in ("\n", "\r\n"):
            submitted_turns: list[str] = []

            async def _record_turn(line: str, wire: object) -> None:
                submitted_turns.append(line)

            app = _make_app(tmp_path)
            app.agent_session.run_turn = _record_turn
            async with app.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app.query_one(PromptInput)
                raw_paste = separator.join(f"line {i}" for i in range(40))
                parser = XTermParser()
                for event in parser.feed(raw_paste):
                    app.post_message(event)

                for _ in range(100):
                    await asyncio.sleep(0.02)
                    await pilot.pause()
                    if prompt.text == "[Pasted text #1 +40 lines]":
                        break
                assert prompt.text == "[Pasted text #1 +40 lines]"
                assert "line 39" not in prompt.text

                await pilot.press("enter")
                await pilot.pause()
                assert "[Pasted text #1 +40 lines]" in _log_text(app)
            assert submitted_turns and "line 39" in submitted_turns[0]

            app2 = _make_app(tmp_path)
            async with app2.run_test(size=(100, 30)) as pilot:
                await pilot.pause()
                prompt = app2.query_one(PromptInput)
                parser = XTermParser()
                for event in parser.feed("first\nsecond"):
                    app2.post_message(event)
                for _ in range(100):
                    await asyncio.sleep(0.02)
                    await pilot.pause()
                    if prompt.text == "first\nsecond":
                        break
                assert prompt.text == "first\nsecond"

    asyncio.run(run())


def test_prompt_input_highlights_paste_tokens(tmp_path: Path) -> None:
    """Cached paste tokens are styled distinctly in the prompt editor."""
    from rich.style import Style
    from textual.events import Paste

    from agent_code.presentation import style

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            big_paste = "\n".join(f"line {i}" for i in range(40))
            prompt.post_message(Paste(big_paste))
            await pilot.pause()
            token = prompt.text
            prompt.load_text(f"café {token}")
            await pilot.pause()

            token_style = Style.parse(style("prompt.token"))
            segments = [segment for segment in prompt._render_line(0) if segment.text == token]
            assert segments
            assert segments[0].style == token_style

    asyncio.run(run())


def test_prompt_input_deletes_paste_tokens_atomically(tmp_path: Path) -> None:
    """Backspace/Delete remove the whole placeholder token, not one character."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            prompt.paste_cache = app.paste_cache
            token = prompt.paste_cache.register("\n".join(f"line {i}" for i in range(40)))

            prompt.load_text(token)
            prompt.move_cursor((0, len(token)))
            await pilot.press("backspace")
            await pilot.pause()
            assert prompt.text == ""
            assert prompt.cursor_location == (0, 0)

            prompt.load_text(token)
            prompt.move_cursor((0, 10))
            await pilot.press("backspace")
            await pilot.pause()
            assert prompt.text == ""

            prompt.load_text(f"x{token}")
            prompt.move_cursor((0, 1))
            await pilot.press("backspace")
            await pilot.pause()
            assert prompt.text == token

            prompt.load_text(token)
            prompt.move_cursor((0, 0))
            await pilot.press("delete")
            await pilot.pause()
            assert prompt.text == ""

    asyncio.run(run())


def test_stylesheet_contains_no_hex_literals() -> None:
    """styles/default.tcss must resolve colors through AGENT_THEME variables, not inline hex."""
    import re

    tcss_path = (
        Path(__file__).resolve().parent.parent
        / "agent_code"
        / "coding_agent"
        / "modes"
        / "interactive"
        / "styles"
        / "default.tcss"
    )
    content = tcss_path.read_text(encoding="utf-8")
    assert re.search(r"#[0-9a-fA-F]{3,8}\b", content) is None


def test_block_log_pauses_auto_scroll_when_scrolled_up_and_resumes_at_bottom(
    tmp_path: Path,
) -> None:
    """Scrolling up pauses auto-follow; scrolling back to the bottom resumes it."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(80, 12)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            for i in range(20):
                _transcript(app).append_chunk(OutputChunk(f"line {i}\n"))
            await pilot.pause()
            await pilot.pause()
            assert log.max_scroll_y > 0
            assert log.is_vertical_scroll_end

            # User scrolls to the top to inspect earlier lines.
            log.scroll_to(y=0, animate=False)
            await pilot.pause()
            assert log._auto_scroll is False
            assert log.scroll_offset.y == 0

            # New chunks arrive while scrolled up: the viewport must stay at y=0.
            _transcript(app).append_chunk(OutputChunk("new line while reading\n"))
            await pilot.pause()
            await pilot.pause()
            assert log.scroll_offset.y == 0

            # User jumps back to the bottom: auto-scroll resumes for subsequent chunks.
            log.scroll_end(animate=False)
            await pilot.pause()
            assert log._auto_scroll is True
            _transcript(app).append_chunk(OutputChunk("followed line\n"))
            await pilot.pause()
            await pilot.pause()
            assert log.is_vertical_scroll_end

    asyncio.run(run())


def test_block_log_rewraps_markdown_and_prompt_bars_on_resize(tmp_path: Path) -> None:
    """Resizing the terminal re-wraps markdown blocks and re-pads full-width prompts."""

    async def run() -> None:
        prose = " ".join(["word"] * 40) + "\n"
        app = _make_app(
            tmp_path,
            initial_transcript=[
                render_user_prompt("hello"),
                OutputChunk(prose, format="markdown"),
            ],
        )
        async with app.run_test(size=(120, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            wide_width = log.content_width()
            prompt_lines_wide = [line for line in log.plain_text().splitlines() if "hello" in line]
            assert prompt_lines_wide and len(prompt_lines_wide[0]) == wide_width

            await pilot.resize_terminal(70, 30)
            await pilot.pause()
            await pilot.pause()
            narrow_width = log.content_width()
            assert narrow_width < wide_width
            prompt_lines_narrow = [
                line for line in log.plain_text().splitlines() if "hello" in line
            ]
            assert prompt_lines_narrow and len(prompt_lines_narrow[0]) == narrow_width

    asyncio.run(run())


def test_slash_permissions_command_updates_prompt_border(tmp_path: Path) -> None:
    """Switching permission mode via /permissions updates PromptInput's border class."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            assert prompt.has_class("mode-default")

            app.submit_prompt("/permissions plan")
            await pilot.pause()
            assert app.agent_session.state.permission_mode == "plan"
            assert prompt.has_class("mode-plan")

    asyncio.run(run())


def test_transcript_tracks_parallel_active_tools() -> None:
    """Completing one parallel tool call keeps the remaining active tools on the spinner."""
    sink = TranscriptSink()
    sink.handle_batch(
        [
            TurnStarted(),
            ToolCallStarted(call_id="1", name="read_file", args_preview="{}"),
            ToolCallStarted(call_id="2", name="grep", args_preview="{}"),
        ]
    )
    assert sink.live.active_tool == "read_file (+1 more)"

    sink.handle_batch([ToolCallCompleted(call_id="1", name="read_file")])
    assert sink.live.active_tool == "grep"

    sink.handle_batch([ToolCallCompleted(call_id="2", name="grep")])
    assert sink.live.active_tool is None


# ---- Phase 2 UX & interaction upgrades -------------------------------------


def test_completion_menu_renders_meta_and_respects_cursor_location(tmp_path: Path) -> None:
    """Slash options show meta descriptions; @file completion replaces at the cursor row/col."""
    (tmp_path / "readme.md").write_text("hi\n", encoding="utf-8")

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"/he")
            await pilot.pause()
            menu = app.query_one("#completion", OptionList)
            option = menu.get_option_at_index(0)
            prompt_text = str(option.prompt)
            assert "/help" in prompt_text
            assert "show all available slash commands" in prompt_text

            # Multiline input with cursor on row 0: completion replaces on row 0 only.
            app.prompt_input.load_text("check @read\nsecond line")
            app.prompt_input.move_cursor((0, len("check @read")))
            assert app.completion_controller is not None
            app.completion_controller.refresh()
            await pilot.pause()
            assert menu.display is True

            await pilot.press("tab")
            await pilot.pause()
            assert app.prompt_input.text == "check readme.md\nsecond line"

    asyncio.run(run())


def test_pending_confirm_prompt_supports_single_key_y_n(
    tmp_path: Path,
) -> None:
    """Confirm requests open OptionList, accept y/n or arrows+Enter, and swallow typing."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)
            task1 = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {"type": "confirm", "message": "Run bash?", "default": False}
                )
            )
            await pilot.pause()
            assert menu.display is True
            assert menu.highlighted == 1  # default=False highlights "No"

            await pilot.press("y")
            await pilot.pause()
            assert await task1 is True
            assert app.prompt_modal is not None and not app.prompt_modal.is_active
            assert menu.display is False
            assert app.prompt_input.text == ""
            assert "Run bash? → yes" in _log_text(app)

            task2 = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {"type": "confirm", "message": "Apply edit?", "default": False}
                )
            )
            await pilot.pause()

            await pilot.press("n")
            await pilot.pause()
            assert await task2 is False
            assert app.agent_session.state.permission_mode == "default"

    asyncio.run(run())


def test_pending_choice_prompt_supports_arrow_navigation_and_enter(tmp_path: Path) -> None:
    """Choice requests open OptionList without duplicating options in LiveArea."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {
                        "type": "choice",
                        "question": "Pick a target",
                        "labels": ["Alpha", "Beta"],
                        "default": 0,
                    }
                )
            )
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)
            assert menu.display is True
            assert app.session_presenter.live.pending_preview == []

            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()
            assert await task == "2"
            assert menu.display is False
            assert "Pick a target → Beta" in _log_text(app)

    asyncio.run(run())


def test_render_live_colors_diff_preview_lines() -> None:
    """Diff lines in LiveArea.pending_preview get green/red/cyan styles instead of flat amber."""
    from agent_code.coding_agent.modes.interactive.theme import PALETTE
    from agent_code.presentation import LiveArea, render_live

    live = LiveArea()
    live.pending_preview = [
        "--- a/foo.py",
        "+++ b/foo.py",
        "@@ -1 +1 @@",
        "-old",
        "+new",
    ]
    rendered = render_live(live, columns=80, now=1.0)
    span_styles = [str(span.style) for span in rendered.spans]
    assert any(PALETTE.success in style for style in span_styles)
    assert any(PALETTE.error in style for style in span_styles)
    assert any(PALETTE.accent in style for style in span_styles)


def test_prompt_input_history_recall_and_draft_preservation(tmp_path: Path) -> None:
    """Up/Down recalls submitted prompts and preserves the current unsubmitted draft."""

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            await pilot.press(*"first prompt")
            await pilot.press("enter")
            await pilot.pause()

            await pilot.press(*"second prompt")
            await pilot.press("enter")
            await pilot.pause()

            await pilot.press(*"draft text")
            await pilot.pause()
            assert app.prompt_input.text == "draft text"

            await pilot.press("up")
            await pilot.pause()
            assert app.prompt_input.text == "second prompt"

            await pilot.press("up")
            await pilot.pause()
            assert app.prompt_input.text == "first prompt"

            await pilot.press("down")
            await pilot.pause()
            assert app.prompt_input.text == "second prompt"

            await pilot.press("down")
            await pilot.pause()
            assert app.prompt_input.text == "draft text"

    asyncio.run(run())


def test_ctrl_o_toggles_latest_collapsible_block_and_formats_edit_diff(
    tmp_path: Path,
) -> None:
    """Ctrl+O expands/collapses the latest foldable block; file_edit blocks format a diff."""
    import json

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            args_json = json.dumps(
                {
                    "file_path": "a.py",
                    "old_string": "x = 1\n",
                    "new_string": "x = 2\n",
                }
            )
            app.session_presenter.commit_item(
                ToolCallItem(
                    name="file_edit",
                    args_preview=args_json,
                    status="ok",
                    args_full=args_json,
                    result="edited a.py",
                )
            )
            await pilot.pause()
            block = app.query_one(ToolCallBlock)
            step = app.query_one(StepBlock)
            assert step.collapsed is True
            assert block.collapsed is False

            await pilot.press("ctrl+o")
            await pilot.pause()
            assert step.collapsed is False
            assert block.collapsed is False

            await pilot.press("ctrl+o")
            await pilot.pause()
            assert step.collapsed is True
            assert block.collapsed is True

    asyncio.run(run())


def test_block_log_streams_open_paragraph_in_place_and_keeps_live_clean(
    tmp_path: Path,
) -> None:
    """TextDelta streams in-place into BlockLog while LivePanel only shows spinner/preview."""
    from agent_code.coding_agent.modes.interactive.chrome.panels import LivePanel

    async def run() -> None:
        persisted: list[TranscriptItem] = []
        app = _make_app(tmp_path, on_transcript=persisted.append)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)
            live_panel = app.query_one(LivePanel)

            def feed(batch: list[WireEvent]) -> None:
                app.apply_wire_batch(batch)

            # Stream an incomplete first paragraph: rendered in BlockLog immediately,
            # absent from LivePanel, and not yet written to the transcript sidecar.
            feed([TurnStarted(), TextDelta("**hello")])
            await pilot.pause()
            text_blocks = list(log.query(TextBlock))
            assert len(text_blocks) == 1
            first_block = text_blocks[0]
            assert "hello" in _log_text(app)
            assert "hello" not in str(live_panel.content)
            assert persisted == []

            # Next delta updates the same TextBlock in place.
            feed([TextDelta(" world**")])
            await pilot.pause()
            text_blocks = list(log.query(TextBlock))
            assert text_blocks == [first_block]
            assert "hello world" in _log_text(app)
            assert persisted == []

            # A blank line closes paragraph 1 (persisting it once) and opens paragraph 2.
            feed([TextDelta("\n\nSecond para")])
            await pilot.pause()
            text_blocks = list(log.query(TextBlock))
            assert len(text_blocks) == 2
            assert text_blocks[0] is first_block
            assert persisted == [OutputChunk("**hello world**\n\n", format="markdown")]
            assert "Second para" in _log_text(app)
            assert "Second para" not in str(live_panel.content)

            # A tool call finalizes paragraph 2 in place and mounts a StepBlock after it.
            second_block = text_blocks[1]
            feed(
                [
                    ToolCallStarted(call_id="1", name="bash", args_preview="{}"),
                    ToolCallCompleted(call_id="1", name="bash"),
                    TextDelta("Done."),
                    TurnEnded(),
                ]
            )
            await pilot.pause()
            children = list(log.children)
            assert [type(c) for c in children] == [TextBlock, TextBlock, StepBlock, TextBlock]
            assert children[0] is first_block
            assert children[1] is second_block
            assert [type(item).__name__ for item in persisted] == [
                "OutputChunk",
                "OutputChunk",
                "ToolCallItem",
                "OutputChunk",
            ]

    asyncio.run(run())


# ---- /resume session selection & hot-reload ---------------------------------


def test_resume_command_direct_switches_and_hot_reloads_session(tmp_path: Path) -> None:
    """`/resume <id>` clears old blocks, replays target transcript without re-persisting,
    restores preferences and context budget, and routes new turns to the resumed session."""
    from agent_code.coding_agent import ContextBudget, Session

    target = Session.create(tmp_path)
    target.save_preferences(permission_mode="plan", model="deepseek-reasoner")
    target.append_messages(
        [
            {"role": "user", "content": "design architecture"},
            {"role": "assistant", "content": "here is the plan"},
        ]
    )
    target.append_transcript(render_user_prompt("design architecture"))
    target.append_transcript(ThinkingItem("analyzing modules", duration=1.2))
    target.append_transcript(OutputChunk("here is the plan\n\n", format="markdown"))
    initial_sidecar_lines = target.transcript_path.read_text(encoding="utf-8").splitlines()

    async def run() -> None:
        app = _make_app(tmp_path, initial_output=OutputChunk("BANNER\n"))
        app.agent_session.state.context_budget = ContextBudget(100_000)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.session_presenter.commit_item(OutputChunk("old session text\n"))
            await pilot.pause()
            assert "old session text" in _log_text(app)

            app.submit_prompt(f"/resume {target.session_id}")
            await pilot.pause()

            text = _log_text(app)
            assert "BANNER" in text
            assert "old session text" not in text
            assert "design architecture" in text
            assert "here is the plan" in text
            assert f"Resumed session {target.session_id}" in text
            assert app.query_one(StepBlock).collapsed is True
            assert app.query_one(ThinkingBlock).collapsed is False

            # Preferences and UI mode border updated from the resumed session.
            assert app.agent_session.state.permission_mode == "plan"
            assert app.agent_session.state.model == "deepseek-reasoner"
            assert app.query_one(PromptInput).has_class("mode-plan")
            assert app.session is not None and app.session.session_id == target.session_id
            assert app.agent_session.state.context_budget.estimated_tokens > 0

            # Replay is draw-only: sidecar file was not polluted by replayed items.
            after_resume_lines = target.transcript_path.read_text(encoding="utf-8").splitlines()
            assert after_resume_lines == initial_sidecar_lines

            # Subsequent live output persists into the newly resumed session.
            await pilot.press(*"follow up")
            await pilot.press("enter")
            await pilot.pause()
            updated_lines = target.transcript_path.read_text(encoding="utf-8").splitlines()
            assert len(updated_lines) > len(initial_sidecar_lines)

    asyncio.run(run())


def test_resume_command_opens_interactive_picker_and_switches_on_enter(
    tmp_path: Path,
) -> None:
    """`/resume` without args opens the OptionList session selector and hot-reloads on Enter."""
    import os

    from agent_code.coding_agent import Session

    older = Session.create(tmp_path)
    older.append_messages([{"role": "user", "content": "older topic"}])
    older.append_transcript(OutputChunk("older transcript line\n"))

    newer = Session.create(tmp_path)
    newer.append_messages([{"role": "user", "content": "newer topic"}])
    newer.append_transcript(OutputChunk("newer transcript line\n"))

    now = newer.file_path.stat().st_mtime
    os.utime(older.file_path, (now - 20, now - 20))
    os.utime(newer.file_path, (now + 20, now + 20))

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)

            app.submit_prompt("/resume")
            for _ in range(100):
                await pilot.pause(0.01)
                if menu.display:
                    break
            assert menu.display is True
            assert app.prompt_modal is not None and app.prompt_modal.is_active

            # Move down to the second session (`older`) and press Enter.
            await pilot.press("down")
            await pilot.press("enter")
            await pilot.pause()

            assert menu.display is False
            assert app.session is not None and app.session.session_id == older.session_id
            assert "older transcript line" in _log_text(app)
            assert f"Resumed session {older.session_id}" in _log_text(app)

            # `/context` reflects the newly resumed session ID.
            app.submit_prompt("/context")
            await pilot.pause()
            assert f"session: {older.session_id}" in _log_text(app)

    asyncio.run(run())


def test_resume_picker_escape_cancels_without_switching(tmp_path: Path) -> None:
    from agent_code.coding_agent import Session

    saved = Session.create(tmp_path)
    saved.append_messages([{"role": "user", "content": "saved session"}])

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)

            app.submit_prompt("/resume")
            for _ in range(100):
                await pilot.pause(0.01)
                if menu.display:
                    break
            assert menu.display is True

            await pilot.press("escape")
            await pilot.pause()
            assert menu.display is False
            assert app.session is None
            assert "Resume cancelled." in _log_text(app)

    asyncio.run(run())
    reloaded = Session.load_by_id(tmp_path, saved.session_id)
    assert reloaded is not None
    assert not any("Resume cancelled." in chunk.text for chunk in reloaded.transcript_chunks)


def test_completion_suggests_session_ids_for_resume_argument(tmp_path: Path) -> None:
    from agent_code.coding_agent import Session

    session = Session.create(tmp_path)
    session.append_messages([{"role": "user", "content": "refactor parser"}])

    source = CompletionSource(default_slash_registry(), tmp_path)
    suggestions, replace_len = source.suggestions(f"/resume {session.session_id[:4]}")

    assert [s.insert for s in suggestions] == [f"/resume {session.session_id}"]
    assert replace_len == len(f"/resume {session.session_id[:4]}")
    assert "refactor parser" in suggestions[0].meta


def test_ctrl_c_during_active_approval_prompt_aborts_turn_and_settles_default(
    tmp_path: Path,
) -> None:
    """Pressing Ctrl+C while a turn awaits an approval sets abort_event, dismisses the
    menu, and settles the prompt with the cancel answer."""
    turn_result: list[tuple[bool, bool]] = []

    async def blocking_turn(line: str, wire: object) -> None:
        assert app.agent_session.state.asker is not None
        ans = await app.agent_session.state.asker(
            {"type": "confirm", "message": "Run slow command?", "default": False}
        )
        turn_result.append((bool(ans), app.agent_session.state.abort_event.is_set()))

    async def run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)
            app.submit_prompt("do something")

            for _ in range(30):
                await pilot.pause(0.02)
                if menu.display:
                    break
            assert menu.display is True
            assert app.prompt_modal is not None and app.prompt_modal.is_active
            assert app.agent_session.busy

            await pilot.press("ctrl+c")
            for _ in range(30):
                await pilot.pause(0.02)
                if not app.agent_session.busy:
                    break

            assert not menu.display
            assert not app.prompt_modal.is_active
            assert not app.agent_session.busy
            assert turn_result == [(False, True)]
            assert app.is_running

    app = _make_app(tmp_path)
    app.agent_session.run_turn = blocking_turn
    asyncio.run(run())


def test_external_abort_event_settles_ask_and_dismisses_modal(
    tmp_path: Path,
) -> None:
    """If abort_event is set externally while a turn awaits a prompt, the await returns
    the cancel answer within a polling interval and the modal is dismissed."""
    turn_result: list[str] = []

    async def blocking_turn(line: str, wire: object) -> None:
        assert app.agent_session.state.asker is not None
        ans = await app.agent_session.state.asker(
            {"type": "choice", "question": "Pick one", "labels": ["A", "B"], "default": 0}
        )
        turn_result.append(str(ans))

    async def run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)
            app.submit_prompt("ask me")

            for _ in range(30):
                await pilot.pause(0.02)
                if menu.display:
                    break
            assert menu.display is True

            app.agent_session.state.abort_event.set()
            for _ in range(30):
                await pilot.pause(0.03)
                if not app.agent_session.busy and not menu.display:
                    break

            assert not menu.display
            assert app.prompt_modal is not None and not app.prompt_modal.is_active
            assert not app.agent_session.busy
            assert turn_result == ["0"]

    app = _make_app(tmp_path)
    app.agent_session.run_turn = blocking_turn
    asyncio.run(run())


def test_mutating_slash_commands_blocked_while_turn_is_busy(tmp_path: Path) -> None:
    """While a turn is running (_busy is set), /undo and /resume <id> are blocked
    so the UI thread cannot overwrite files or swap sessions mid-turn."""
    from agent_code.coding_agent import Session
    from agent_code.coding_agent.core.file_history import backup

    target_file = tmp_path / "code.py"
    target_file.write_text("original\n", encoding="utf-8")
    backup(tmp_path, target_file, "original\n")
    target_file.write_text("in-flight edit\n", encoding="utf-8")
    other_session = Session.create(tmp_path)

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.agent_session.busy = True
            try:
                app.submit_prompt("/undo code.py")
                app.submit_prompt(f"/resume {other_session.session_id}")
                await pilot.pause()

                log_text = _log_text(app)
                assert "Cannot /undo while a turn is running." in log_text
                assert "Cannot /resume while a turn is running." in log_text
                assert target_file.read_text(encoding="utf-8") == "in-flight edit\n"
                assert app.session is None
            finally:
                app.agent_session.busy = False

    asyncio.run(run())


def test_busy_submit_queues_in_live_panel_and_ctrl_j_promotes_to_steer(tmp_path: Path) -> None:
    """Submitting a prompt while busy displays it in LivePanel as queued (not yet in BlockLog),
    and pressing Ctrl+J promotes it to steering without inserting a newline in PromptInput."""
    from agent_code.coding_agent.modes.interactive.chrome.panels import LivePanel

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            live = app.query_one(LivePanel)
            app.agent_session.busy = True
            try:
                await pilot.press(*"focus on tests")
                await pilot.press("enter")
                await pilot.pause()

                assert prompt.text == ""
                assert "focus on tests" not in _log_text(app)
                live_plain = str(live.content)
                assert '⏳ queued: "focus on tests"  (ctrl+j to steer)' in live_plain

                # Typing text and pressing ctrl+j does not insert a newline in PromptInput;
                # instead it promotes the queued message into steer_queue.
                await pilot.press(*"draft")
                await pilot.press("ctrl+j")
                await pilot.pause()

                assert prompt.text == "draft"
                assert "\n" not in prompt.text
                live_after = str(live.content)
                assert '↪ steering: "focus on tests"' in live_after
                assert "⏳ queued:" not in live_after
                queued, steering = app.agent_session.state.pending_prompts_snapshot()
                assert queued == []
                assert steering == ["focus on tests"]
            finally:
                app.agent_session.state.drain_steer()
                app.agent_session.state.drain_input()
                app.agent_session.busy = False

    asyncio.run(run())


def test_end_to_end_steer_consumes_mid_turn_and_renders_prompt_in_order(tmp_path: Path) -> None:
    """When a user queues a message during a running turn and presses Ctrl+J, run_agent
    consumes the steer message after the current tool call, echoes it in BlockLog after
    the StepBlock, and clears LivePanel's steering indicator."""
    import threading

    from agent_code.coding_agent import default_tools, run_agent
    from agent_code.coding_agent.modes.interactive.chrome.panels import LivePanel
    from agent_code.llm import ModelResponse, ModelStreamEvent, ToolCall
    from agent_code.presentation import Wire

    step1_started = threading.Event()
    release_step1 = threading.Event()

    class _TwoStepBlockingProvider:
        def __init__(self) -> None:
            self.calls = 0
            self.seen_messages: list[list[dict[str, object]]] = []

        async def complete_stream(
            self,
            messages: list[dict[str, object]],
            tools: list[object] | None = None,
            system: str | None = None,
            *,
            signal: object = None,
        ):
            self.calls += 1
            self.seen_messages.append([dict(m) for m in messages])
            if self.calls == 1:
                step1_started.set()
                await asyncio.to_thread(release_step1.wait, 5.0)
                response = ModelResponse(
                    tool_calls=[ToolCall(id="c1", name="glob", arguments={"pattern": "step1*"})],
                    assistant_content=[
                        {
                            "type": "tool_use",
                            "id": "c1",
                            "name": "glob",
                            "input": {"pattern": "step1*"},
                        }
                    ],
                )
            else:
                response = ModelResponse(text="final steered reply")
                yield ModelStreamEvent(type="text_delta", text="final steered reply")
            yield ModelStreamEvent(type="completed", response=response)

    provider = _TwoStepBlockingProvider()
    app = _make_app(tmp_path)

    async def _run_turn(line: str, wire: Wire) -> None:
        await run_agent(
            line,
            provider,
            default_tools(),
            app.agent_session.state,
            cwd=tmp_path,
            wire=wire,
        )

    app.agent_session.run_turn = _run_turn

    async def run() -> None:
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            app.submit_prompt("initial request")

            for _ in range(40):
                await pilot.pause(0.02)
                if step1_started.is_set():
                    break
            assert step1_started.is_set()
            assert app.agent_session.busy

            # Submit while busy -> enters normal queue
            app.submit_prompt("steer instruction")
            await pilot.pause()
            live = app.query_one(LivePanel)
            assert '⏳ queued: "steer instruction"' in str(live.content)

            # Press ctrl+j -> promotes to steer
            await pilot.press("ctrl+j")
            await pilot.pause()
            assert '↪ steering: "steer instruction"' in str(live.content)

            # Allow step 1 to finish tool execution and proceed to step 2
            release_step1.set()
            for _ in range(60):
                await pilot.pause(0.03)
                if not app.agent_session.busy:
                    break

            assert not app.agent_session.busy
            assert provider.calls == 2
            log_plain = _log_text(app)
            assert "initial request" in log_plain
            assert "steer instruction" in log_plain
            assert "final steered reply" in log_plain
            assert "steering:" not in str(live.content)

    asyncio.run(run())


# ---- UI visual polish & detail formatting ----------------------------------


def test_format_tool_detail_highlights_bash_and_dict_arguments() -> None:
    """Bash body is its output; diff/dict tools format structured details without labels."""
    import json

    from agent_code.coding_agent.modes.interactive.theme import PALETTE
    from agent_code.coding_agent.modes.interactive.transcript.formatting import format_tool_detail

    bash_detail = format_tool_detail(
        ToolCallItem(
            name="bash",
            args_preview='{"command": "pytest -q"}',
            status="ok",
            args_full=json.dumps({"command": "pytest -q", "timeout": 30}),
            result="1 passed",
        )
    )
    assert bash_detail.plain == "1 passed"
    bash_styles = [str(span.style) for span in bash_detail.spans]
    assert any(PALETTE.muted in s for s in bash_styles)

    read_detail = format_tool_detail(
        ToolCallItem(
            name="read_file",
            args_preview="",
            status="error",
            args_full=json.dumps({"path": "missing.py", "limit": 50}),
            result="File not found",
        )
    )
    assert "path: missing.py" in read_detail.plain
    assert "limit: 50" in read_detail.plain
    assert "File not found" in read_detail.plain
    assert "result:" not in read_detail.plain
    err_styles = [str(span.style) for span in read_detail.spans]
    assert any(PALETTE.error in s for s in err_styles)


def test_live_panel_skips_identical_frames_and_relayouts_only_on_height_change() -> None:
    """Spinner ticks redraw changed rows without forcing a layout pass every 120ms."""
    from rich.text import Text
    from textual.visual import VisualType

    from agent_code.coding_agent.modes.interactive.chrome.panels import LivePanel

    class _RecordingLivePanel(LivePanel):
        def __init__(self) -> None:
            super().__init__()
            self.layout_flags: list[bool] = []

        def update(self, content: VisualType = "", *, layout: bool = True) -> None:
            self.layout_flags.append(layout)

    panel = _RecordingLivePanel()
    first = Text("⠋ thinking · 1s")
    panel.show(first)
    panel.show(Text("⠋ thinking · 1s"))  # identical frame from a streaming batch
    assert panel.layout_flags == [True]

    panel.show(Text("⠙ thinking · 1s"))  # new spinner frame, same single row
    assert panel.layout_flags == [True, False]

    panel.show(Text("⠙ thinking · 1s\n⏸ diff a.py"))  # height grew
    assert panel.layout_flags == [True, False, True]


def test_render_live_styles_spinner_segments_and_approval_headers() -> None:
    """Spinner lines separate activity, elapsed time, and interrupt hint styles."""
    from agent_code.coding_agent.modes.interactive.theme import PALETTE
    from agent_code.presentation import LiveArea, render_live

    live = LiveArea()
    live.turn_active = True
    live.turn_started_at = 10.0
    live.active_tool = "read_file"
    live.pending_preview = [
        "⏸ diff src/app.py — waiting for approval",
        "╭─ Plan ─╮",
    ]
    rendered = render_live(live, columns=80, now=14.0)
    assert "read_file · 4s  esc to interrupt" in rendered.plain
    span_styles = [str(span.style) for span in rendered.spans]
    assert any(PALETTE.accent in s for s in span_styles)
    assert any(PALETTE.muted in s for s in span_styles)
    assert any(PALETTE.faint in s for s in span_styles)
    assert any(PALETTE.warning in s for s in span_styles)
    assert any(PALETTE.info in s for s in span_styles)


def test_markdown_fragments_use_palette_panel_background_for_code() -> None:
    """Inline and fenced code blocks use PALETTE.panel instead of harsh black or olive."""
    from agent_code.coding_agent.modes.interactive.theme import PALETTE
    from agent_code.presentation import markdown_fragments

    frags = markdown_fragments("Use `foo()` or:\n\n```python\nx = 1\n```\n")
    styles = [style for style, _ in frags if style]
    assert any(PALETTE.panel in s for s in styles)
    assert not any("#272822" in s for s in styles)


def test_prompt_input_is_minimal_and_collapsible_spans_track_state(
    tmp_path: Path,
) -> None:
    """PromptInput shows no border titles or placeholder hints; mode classes still track."""
    from textual.content import Content

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.query_one(PromptInput)
            assert not prompt.border_title
            assert not prompt.border_subtitle
            assert prompt.placeholder == ""
            assert prompt.cursor_blink is False
            from agent_code.coding_agent.modes.interactive.theme import PALETTE

            cursor_style = prompt.get_component_rich_style("text-area--cursor")
            assert cursor_style.bgcolor is not None and cursor_style.bgcolor.name == PALETTE.cursor
            assert cursor_style.color is not None and cursor_style.color.name == PALETTE.bg
            assert prompt.has_class("mode-default")

            await pilot.press("shift+tab")
            await pilot.pause()
            assert prompt.has_class("mode-plan")
            assert not prompt.border_title
            assert prompt.placeholder == ""

            await pilot.press("shift+tab")
            await pilot.pause()
            assert prompt.has_class("mode-full")
            assert not prompt.border_title
            assert prompt.placeholder == ""

            app.session_presenter.commit_item(ThinkingItem("deep thought", duration=0.45))
            app.session_presenter.commit_item(
                ToolCallItem(
                    name="bash",
                    args_preview='{"command": "ls"}',
                    status="ok",
                    args_full='{"command": "ls"}',
                )
            )
            await pilot.pause()

            step = app.query_one(StepBlock)
            tb = app.query_one(ThinkingBlock)
            tc = app.query_one(ToolCallBlock)
            assert step._title.collapsed_symbol == "󰅂"
            assert step._title.expanded_symbol == "󰅀"
            assert tb._title.collapsed_symbol == ""
            assert tc._title.collapsed_symbol == ""
            assert isinstance(step._title.label, Content) and len(step._title.label.spans) == 0
            assert isinstance(tb._title.label, Content) and len(tb._title.label.spans) >= 2
            assert isinstance(tc._title.label, Content) and len(tc._title.label.spans) >= 2

    asyncio.run(run())


# ---- streaming render coalescing -------------------------------------------


def test_should_coalesce_stream_render_keeps_short_paragraphs_live() -> None:
    """Short paragraphs re-render on every delta; long ones only every growth step."""
    from agent_code.coding_agent.modes.interactive.transcript.presenter import (
        STREAM_COALESCE_GROWTH_CHARS,
        STREAM_COALESCE_MIN_CHARS,
        should_coalesce_stream_render,
    )

    assert should_coalesce_stream_render(0, 10) is False
    assert should_coalesce_stream_render(0, STREAM_COALESCE_MIN_CHARS) is False
    # Past the threshold a small tail is deferred ...
    assert should_coalesce_stream_render(STREAM_COALESCE_MIN_CHARS, STREAM_COALESCE_MIN_CHARS + 10)
    # ... but enough new text always triggers a render.
    assert (
        should_coalesce_stream_render(
            STREAM_COALESCE_MIN_CHARS,
            STREAM_COALESCE_MIN_CHARS + STREAM_COALESCE_GROWTH_CHARS,
        )
        is False
    )


def test_long_streamed_paragraph_coalesces_renders_without_losing_text(tmp_path: Path) -> None:
    """A long open paragraph skips intermediate re-renders, yet the committed block is complete."""
    from agent_code.coding_agent.modes.interactive.transcript.presenter import (
        STREAM_COALESCE_MIN_CHARS,
    )

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            log = app.query_one(BlockLog)

            def feed(batch: list[WireEvent]) -> None:
                app.apply_wire_batch(batch)

            body = "word " * ((STREAM_COALESCE_MIN_CHARS // 5) + 100)
            feed([TurnStarted(), TextDelta(body)])
            await pilot.pause()
            rendered = _transcript(app).stream_rendered_chars
            assert rendered >= len(body)

            # A short tail is coalesced: the block is not re-laid-out for every delta.
            feed([TextDelta("tail")])
            await pilot.pause()
            assert _transcript(app).stream_rendered_chars == rendered
            block = log.query_one(TextBlock)
            assert "tail" not in str(block.content)

            # Closing the paragraph commits the full text, tail included.
            feed([TextDelta("\n\n")])
            await pilot.pause()
            assert not _transcript(app).has_streaming_block
            committed = _log_text(app)
            assert "tail" in committed
            assert committed.count("word") == body.count("word")

    asyncio.run(run())


# ---- headless AgentSession (decoupled from Textual UI) ---------------------


def test_headless_agent_session_runs_turns_routes_slash_and_polls_cron(tmp_path: Path) -> None:
    """AgentSession operates completely without Textual or TranscriptSink: it emits one-way
    SessionEvents (WireBatch, SessionSwitched, SessionExitRequested) to subscribed listeners."""
    from agent_code.coding_agent import (
        Session,
        SessionEvent,
        SessionExitRequested,
        SessionStateChanged,
        SessionSwitched,
        WireBatch,
    )
    from agent_code.presentation import Line, Wire

    saved = Session.create(tmp_path)
    saved.save_preferences(permission_mode="plan", model="custom-m")
    saved.append_transcript(OutputChunk("saved line\n"))

    received_events: list[SessionEvent] = []
    due_prompts = ["cron hello"]

    async def fake_turn(prompt: str, wire: Wire) -> None:
        wire.send(TextDelta(f"reply:{prompt}\n\n"))

    state = RuntimeState(permission_mode="default", model="mock", provider="mock")
    agent_session = AgentSession(
        state,
        run_turn=fake_turn,
        initial_transcript=[OutputChunk("initial item\n")],
        poll_due=lambda: [due_prompts.pop(0)] if due_prompts else [],
        slash_registry=default_slash_registry(),
        cwd=tmp_path,
    )
    assert not hasattr(agent_session, "transcript")
    assert not hasattr(agent_session, "live")
    unsubscribe = agent_session.subscribe(received_events.append)

    assert agent_session.take_initial_transcript() == [OutputChunk("initial item\n")]
    assert agent_session.take_initial_transcript() == []

    async def run() -> None:
        agent_session.start()
        try:
            agent_session.submit_text("first turn")
            agent_session.poll_cron()
            for _ in range(30):
                await asyncio.sleep(0.01)
                wire_events = [
                    e
                    for batch in received_events
                    if isinstance(batch, WireBatch)
                    for e in batch.events
                ]
                if any(
                    isinstance(e, TextDelta) and "reply:cron hello" in e.text for e in wire_events
                ):
                    break

            wire_events = [
                e for batch in received_events if isinstance(batch, WireBatch) for e in batch.events
            ]
            deltas = [e.text for e in wire_events if isinstance(e, TextDelta)]
            assert any("reply:first turn" in t for t in deltas)
            assert any("reply:cron hello" in t for t in deltas)

            # Slash commands and session switch emit one-way SessionSwitched event
            agent_session.submit_text(f"/resume {saved.session_id}")
            assert agent_session.session is not None
            assert agent_session.session.session_id == saved.session_id
            assert state.permission_mode == "plan"
            assert state.model == "custom-m"
            switched = [e for e in received_events if isinstance(e, SessionSwitched)]
            assert len(switched) == 1
            assert any(
                isinstance(i, OutputChunk) and "saved line" in i.text
                for i in switched[0].replay_items
            )

            # State changes carry a self-contained state snapshot.
            received_events.clear()
            mode = agent_session.cycle_permission_mode()
            changed = [e for e in received_events if isinstance(e, SessionStateChanged)]
            assert len(changed) == 1
            assert changed[0].permission_mode == mode == "fullAccess"
            assert changed[0].model == "custom-m"
            assert changed[0].provider == "mock"
            assert changed[0].queued_prompts == ()

            # Local slash output travels through the unified Line wire event with spans.
            received_events.clear()
            agent_session.submit_text("/help")
            slash_events = [
                e for batch in received_events if isinstance(batch, WireBatch) for e in batch.events
            ]
            assert any(isinstance(e, Line) and e.spans for e in slash_events)

            agent_session.submit_text("/exit")
            assert any(isinstance(e, SessionExitRequested) for e in received_events)
        finally:
            unsubscribe()
            agent_session.stop()

    asyncio.run(run())


# ---- interactive presenter / modal / completion boundaries -------------------


def test_session_presenter_live_property_is_isolated_snapshot(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            snapshot = app.session_presenter.live
            snapshot.pending_preview.append("injected")
            snapshot.turn_active = True
            fresh = app.session_presenter.live
            assert fresh.pending_preview == []
            assert fresh.turn_active is False

    asyncio.run(run())


def test_modal_hides_completion_and_renders_preview_overlay(tmp_path: Path) -> None:
    """Opening a modal hides completion; global key capture beats priority bindings/focus."""
    from agent_code.coding_agent.modes.interactive.chrome.panels import LivePanel

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            completion_menu = app.query_one("#completion", OptionList)
            prompt_menu = app.query_one("#prompt-menu", OptionList)
            await pilot.press("/")
            await pilot.pause()
            assert completion_menu.display is True

            task = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {
                        "type": "confirm",
                        "message": "Apply edit?",
                        "default": False,
                        "header": "diff a.py — waiting for approval",
                        "detail": "--- a.py\n+++ a.py",
                    }
                )
            )
            await pilot.pause()
            assert completion_menu.display is False
            assert prompt_menu.display is True
            live = app.query_one(LivePanel)
            assert "diff a.py" in str(live.content)

            # Focus away and press a priority binding; the modal still owns the keyboard.
            app.query_one(BlockLog).focus()
            await pilot.pause()
            await pilot.press("shift+tab")
            await pilot.pause()
            assert app.agent_session.state.permission_mode == "default"
            await pilot.press("y")
            await pilot.pause()
            assert await task is True
            assert prompt_menu.display is False
            assert completion_menu.display is False
            assert "diff a.py" not in str(app.query_one(LivePanel).content)

    asyncio.run(run())


def test_completion_does_not_accept_stale_suggestions_after_text_changes(
    tmp_path: Path,
) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.prompt_input
            menu = app.query_one("#completion", OptionList)
            await pilot.press("/")
            await pilot.pause()
            assert menu.display is True

            prompt.load_text("hello")
            app.completion_controller.accept()
            assert prompt.text == "hello"
            assert menu.display is False

    asyncio.run(run())


def test_confirm_prompt_ignores_unmapped_letter_key(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            task = asyncio.create_task(
                app.prompt_coordinator.ask({"type": "confirm", "message": "Run?", "default": False})
            )
            await pilot.pause()
            await pilot.press("a")
            await pilot.pause()
            assert not task.done()
            assert app.prompt_modal.is_active
            await pilot.press("n")
            await pilot.pause()
            assert await task is False

    asyncio.run(run())


def test_resume_picker_does_not_override_active_prompt(tmp_path: Path) -> None:
    from agent_code.coding_agent import Session

    Session.create(tmp_path)

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)
            task = asyncio.create_task(
                app.prompt_coordinator.ask({"type": "confirm", "message": "Run?", "default": False})
            )
            await pilot.pause()
            assert menu.display is True

            app.submit_prompt("/resume")
            await pilot.pause()
            await pilot.pause()
            assert app.prompt_modal.is_active
            assert "Cannot open session picker while another prompt is active." in _log_text(app)

            await pilot.press("y")
            await pilot.pause()
            assert await task is True

    asyncio.run(run())


def test_prompt_coordinator_serializes_modal_and_cleans_up_on_cancel(tmp_path: Path) -> None:
    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            menu = app.query_one("#prompt-menu", OptionList)

            first = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {"type": "confirm", "message": "First?", "default": False}
                )
            )
            await pilot.pause()
            assert app.prompt_modal.is_active
            second = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {"type": "confirm", "message": "Second?", "default": False}
                )
            )
            await pilot.pause()
            pending = app.prompt_modal.pending
            assert pending is not None
            assert getattr(pending.model, "message", "") == "First?"

            await pilot.press("y")
            await pilot.pause()
            assert await first is True

            for _ in range(100):
                await pilot.pause(0.01)
                pending = app.prompt_modal.pending
                if pending is not None and getattr(pending.model, "message", "") == "Second?":
                    break
            assert pending is not None
            assert getattr(pending.model, "message", "") == "Second?"
            await pilot.press("n")
            await pilot.pause()
            assert await second is False

            third = asyncio.create_task(
                app.prompt_coordinator.ask(
                    {"type": "confirm", "message": "Third?", "default": False}
                )
            )
            await pilot.pause()
            assert app.prompt_modal.is_active
            third.cancel()
            try:
                await third
            except asyncio.CancelledError:
                pass
            else:
                raise AssertionError("ask task should have been cancelled")
            await pilot.pause()
            assert not app.prompt_modal.is_active
            assert menu.display is False

    asyncio.run(run())


def test_modal_blocks_paste_events(tmp_path: Path) -> None:
    from textual.events import Paste

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            prompt = app.prompt_input
            task = asyncio.create_task(
                app.prompt_coordinator.ask({"type": "confirm", "message": "Run?", "default": False})
            )
            await pilot.pause()
            assert app.prompt_modal.is_active

            app.post_message(Paste("blocked via app"))
            prompt.post_message(Paste("blocked directly"))
            await pilot.pause()
            assert prompt.text == ""

            await pilot.press("y")
            await pilot.pause()
            assert await task is True

    asyncio.run(run())


def test_completion_refresh_failure_closes_menu(tmp_path: Path) -> None:
    from typing import Any

    class _FailingSource:
        def requires_thread(self, line: str) -> bool:
            return True

        def suggestions(self, line: str) -> tuple[list[Any], int]:
            return [], 0

        async def suggestions_async(self, line: str) -> tuple[list[Any], int]:
            raise OSError("scan failed")

    async def run() -> None:
        app = _make_app(tmp_path)
        async with app.run_test(size=(100, 30)) as pilot:
            await pilot.pause()
            ctrl = app.completion_controller
            ctrl.source = cast(Any, _FailingSource())
            app.prompt_input.load_text("@x")
            ctrl.request_refresh()
            for _ in range(50):
                await pilot.pause(0.01)
                if not ctrl.is_open:
                    break
            assert ctrl.is_open is False
            assert app.query_one("#completion", OptionList).display is False

    asyncio.run(run())


def test_session_picker_rechecks_busy_and_modal_after_discovery(tmp_path: Path) -> None:
    from typing import Any

    from agent_code.coding_agent import Session
    from agent_code.coding_agent.modes.interactive.modals.session_picker import (
        open_session_picker,
    )

    Session.create(tmp_path)

    class _FakeModal:
        def __init__(self, active: bool) -> None:
            self.is_active = active
            self.begun = False

        def begin(self, request: Any, *, on_resolve: Any) -> int:
            self.begun = True
            return 1

    async def run() -> None:
        notices: list[OutputChunk] = []
        busy_modal = _FakeModal(active=False)
        await open_session_picker(
            cwd=tmp_path,
            current_id=None,
            modal=cast(Any, busy_modal),
            on_select=lambda _session_id: None,
            on_notice=notices.append,
            is_busy=lambda: True,
        )
        assert busy_modal.begun is False
        assert any("Cannot /resume while a turn is running." in n.text for n in notices)

        notices.clear()
        active_modal = _FakeModal(active=True)
        await open_session_picker(
            cwd=tmp_path,
            current_id=None,
            modal=cast(Any, active_modal),
            on_select=lambda _session_id: None,
            on_notice=notices.append,
            is_busy=lambda: False,
        )
        assert active_modal.begun is False
        assert any("Cannot open session picker" in n.text for n in notices)

    asyncio.run(run())
