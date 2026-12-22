"""Event translation, transcript state-machine, and rendering tests (frontend-agnostic).

Never touches a real terminal: LiveArea / event_to_chunks / TranscriptSink / the
output fragment pipeline are pure functions or injectable state objects, and
run_agent is driven by a fake provider. These are the pieces the one-shot sink and
the Textual frontend share.
"""

from __future__ import annotations

import asyncio
from pathlib import Path
from typing import Any

from rich.cells import cell_len

from agent_code.coding_agent import (
    RuntimeState,
    SlashContext,
    ToolRegistry,
    dispatch_slash,
    run_agent,
)
from agent_code.coding_agent.modes.interactive.input.completer import SlashCompleter
from agent_code.coding_agent.modes.interactive.prompts import (
    build_prompt_options,
    format_prompt_preview,
    format_prompt_question,
)
from agent_code.llm import ModelResponse, ModelStreamEvent
from agent_code.presentation import (
    CommandPreview,
    DiffPreview,
    Line,
    LiveArea,
    OutputChunk,
    PromptEcho,
    Span,
    TextDelta,
    ThinkingDelta,
    ThinkingItem,
    ToolCallCompleted,
    ToolCallItem,
    ToolCallProgress,
    ToolCallStarted,
    TranscriptItem,
    TranscriptSink,
    TurnEnded,
    TurnStarted,
    Wire,
    cap_preview_lines,
    chunk_fragments,
    event_to_chunks,
    fit_width,
    markdown_fragments,
    pad_full_width,
    preview_lines,
    render_user_prompt,
)


class _RecordingSink:
    """Synchronous wire consumer: records every received event batch (flushes on send)."""

    def __init__(self) -> None:
        self.events: list[Any] = []

    def send(self, batch: list[Any]) -> None:
        self.events.extend(batch)

    def texts(self) -> list[str]:
        """The raw TextDelta stream (what it looks like before the consumer assembles lines)."""
        return [e.text for e in self.events if isinstance(e, TextDelta)]


def _collecting_wire() -> tuple[Wire, _RecordingSink]:
    wire = Wire()
    sink = _RecordingSink()
    wire.sink = sink.send
    return wire, sink


def _sink_for_batch() -> TranscriptSink:
    """Fresh TranscriptSink for consume-batch ordering tests."""
    return TranscriptSink()


class _FragmentedProvider:
    def __init__(self, chunks: list[str], final_text: str) -> None:
        self.chunks = chunks
        self.final_text = final_text

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        for chunk in self.chunks:
            yield ModelStreamEvent(type="text_delta", text=chunk)
        yield ModelStreamEvent(
            type="completed",
            response=ModelResponse(text=self.final_text),
        )


class _SequenceProvider:
    """Returns the preset ModelResponses in order, driving several run_agent requests."""

    def __init__(self, responses: list[ModelResponse]) -> None:
        self._responses = list(responses)

    async def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: Any = None,
    ):
        response = self._responses.pop(0)
        if response.text:
            yield ModelStreamEvent(type="text_delta", text=response.text)
        yield ModelStreamEvent(type="completed", response=response)


# ---- run_agent -> wire event stream ----------------------------------------


async def test_run_agent_streaming_reaches_wire_as_text_delta(tmp_path: Path) -> None:
    final_text = "First line complete\n\n- **Ability**: can read, generate and process text"
    provider = _FragmentedProvider(
        ["First line", " complete\n\n- **Abi", "lity**: can read, ", "generate and process text"],
        final_text,
    )
    wire, sink = _collecting_wire()

    result = await run_agent(
        "introduce yourself",
        provider,
        ToolRegistry(),
        RuntimeState(),
        cwd=tmp_path,
        wire=wire,
    )

    assert result.final == final_text
    # Raw deltas go onto the wire unchanged; assembling lines/paragraphs is the
    # consumer's job (LiveArea.feed_stream in the REPL).
    assert "".join(sink.texts()) == final_text


async def test_run_agent_streams_thinking_before_text(tmp_path: Path) -> None:
    """Extended thinking reaches the wire ahead of the visible answer, in stream order."""

    class _ThinkingProvider:
        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            yield ModelStreamEvent(type="thinking_delta", text="let me ")
            yield ModelStreamEvent(type="thinking_delta", text="think")
            yield ModelStreamEvent(type="text_delta", text="42")
            yield ModelStreamEvent(type="completed", response=ModelResponse(text="42"))

    wire, sink = _collecting_wire()

    result = await run_agent(
        "what is 6*7?",
        _ThinkingProvider(),
        ToolRegistry(),
        RuntimeState(),
        cwd=tmp_path,
        wire=wire,
    )

    ordered = [type(e).__name__ for e in sink.events if isinstance(e, (ThinkingDelta, TextDelta))]
    assert ordered == ["ThinkingDelta", "ThinkingDelta", "TextDelta"]
    assert "".join(e.text for e in sink.events if isinstance(e, ThinkingDelta)) == "let me think"
    # Thinking is display-only and never leaks into the final answer.
    assert result.final == "42"


def test_wire_merges_adjacent_text_deltas_in_queue() -> None:
    """When the UI consumes slowly, adjacent TextDeltas merge in place inside the queue
    instead of piling up hundreds of events."""
    wire = Wire()
    # notify only, no sink: simulates async consumption where the UI has not drained yet.
    wire.notify = lambda: None

    for text in ["a", "b", "c"]:
        wire.send(TextDelta(text=text))

    assert len(wire.drain()) == 1


def test_wire_sync_sink_flushes_each_send() -> None:
    """Synchronous sink: every send flushes immediately, events are consumed and never merge."""
    wire = Wire()
    batches: list[list[Any]] = []
    wire.sink = batches.append

    wire.send(Line("one"))
    wire.send(TextDelta("del"))
    wire.send(TextDelta("ta"))

    flat = [e for batch in batches for e in batch]
    assert [type(e).__name__ for e in flat] == ["Line", "TextDelta", "TextDelta"]
    assert flat[1].text == "del" and flat[2].text == "ta"


async def test_run_agent_retries_empty_completion_once(tmp_path: Path) -> None:
    """An empty completion (no text, no tool calls) should retry once instead of finishing."""
    provider = _SequenceProvider(
        [
            ModelResponse(),
            ModelResponse(text="hello world"),
        ]
    )
    wire, sink = _collecting_wire()

    result = await run_agent(
        "hi",
        provider,
        ToolRegistry(),
        RuntimeState(),
        cwd=tmp_path,
        wire=wire,
    )

    assert result.final == "hello world"
    assert any("continue: empty response" in e.text for e in sink.events if isinstance(e, Line))


async def test_run_agent_marks_final_empty_after_retries_exhausted(tmp_path: Path) -> None:
    """When retries are exhausted and the response is still empty, mark it explicitly
    instead of going silent with an empty final."""
    provider = _SequenceProvider(
        [
            ModelResponse(),
            ModelResponse(),
            ModelResponse(text=""),
        ]
    )
    wire, sink = _collecting_wire()

    result = await run_agent(
        "hi",
        provider,
        ToolRegistry(),
        RuntimeState(),
        cwd=tmp_path,
        wire=wire,
    )

    assert result.final == ""
    assert any("final: (empty response)" in e.text for e in sink.events if isinstance(e, Line))


async def test_run_agent_continues_after_max_tokens_truncation(tmp_path: Path) -> None:
    """With stop_reason == "max_tokens", a truncated reply must not count as complete;
    continue once instead."""
    provider = _SequenceProvider(
        [
            ModelResponse(text="The reply was truncated", stop_reason="max_tokens"),
            ModelResponse(text="The rest of the ending"),
        ]
    )
    wire, sink = _collecting_wire()

    result = await run_agent(
        "hi",
        provider,
        ToolRegistry(),
        RuntimeState(),
        cwd=tmp_path,
        wire=wire,
    )

    assert result.final == "The rest of the ending"
    assert any("continue: max_tokens" in e.text for e in sink.events if isinstance(e, Line))


async def test_run_agent_recovers_final_from_streamed_text(tmp_path: Path) -> None:
    """When the final message lacks a text block, rebuild final from the text that was
    actually streamed."""

    class _StreamOnlyProvider:
        async def complete_stream(
            self,
            messages: list[dict[str, Any]],
            tools: list[Any] | None = None,
            system: str | None = None,
            *,
            signal: Any = None,
        ):
            yield ModelStreamEvent(type="text_delta", text="hello")
            yield ModelStreamEvent(type="text_delta", text="world\n")
            yield ModelStreamEvent(type="completed", response=ModelResponse())

    wire, sink = _collecting_wire()

    result = await run_agent(
        "hi",
        _StreamOnlyProvider(),
        ToolRegistry(),
        RuntimeState(),
        cwd=tmp_path,
        wire=wire,
    )

    # The fallback rebuild uses the raw streamed fragments, so the trailing newline survives.
    assert result.final == "helloworld\n"
    assert "".join(sink.texts()) == "helloworld\n"


# ---- LiveArea: streaming tail state machine ---------------------------------


def test_live_area_commits_closed_paragraphs_incrementally() -> None:
    """Incremental commit: a paragraph closed by a blank line is returned at once (to be
    committed to scrollback) and only the tail paragraph stays in the Live area."""
    live = LiveArea()
    assert live.feed_stream("first para line one\nfirst para line two\n") == []
    # A blank line closes the first paragraph -- commit it immediately.
    assert live.feed_stream("\n") == ["first para line one\nfirst para line two\n\n"]
    # The second paragraph is still in progress, not committed.
    assert live.feed_stream("second para") == []
    assert live.feed_stream(" content\n") == []

    # streaming_text() exposes the open second paragraph for BlockLog; Live panel stays empty.
    assert live.streaming_text() == "second para content\n"
    assert live.formatted(columns=80, now=0) == []

    # At turn end, take the open paragraph (including the partial line) as a whole.
    live.feed_stream("tail")
    assert live.flush_paragraph() == "second para content\ntail\n"
    assert live.flush_paragraph() == ""  # idempotent: a second take yields nothing


def test_live_area_code_fence_survives_blank_lines() -> None:
    """Blank lines INSIDE a fenced code block must not close the block: a markdown
    code sample with empty lines is committed as ONE block, not split mid-fence."""
    live = LiveArea()
    assert live.feed_stream("para\n```python\n\nx = 1\n\n```\n") == []
    # Only the blank line AFTER the closing fence closes the block.
    assert live.feed_stream("\nnext\n") == ["para\n```python\n\nx = 1\n\n```\n\n"]

    # An UNTERMINATED fence keeps accumulating (until the closer or turn end).
    live2 = LiveArea()
    assert live2.feed_stream("```py\n\ncode\n") == []
    assert live2.flush_paragraph() == "```py\n\ncode\n"


def test_markdown_fragments_style_real_markdown() -> None:
    """markdown_fragments produces real Rich styles: bold heading, bold text, styled
    code block -- and the plain text survives verbatim (no markup parsing)."""
    frags = markdown_fragments("# Title\n\n**bold** text\n")
    text = "".join(t for _, t in frags)
    assert "Title" in text and "bold" in text and "text" in text
    styles = {s for s, _ in frags}
    assert any("bold" in s for s in styles)  # heading + **bold** got styled
    # Markdown control chars are consumed by the renderer: "#" and "**" are gone.
    assert "#" not in text.replace("Title", "")
    assert "**" not in text


def test_fragment_styles_are_rich_vocabulary_and_parseable() -> None:
    """Fragment styles are Rich inline style strings: every one must parse.

    Regression for: code fences rendered all-underlined because rich's pygments theme
    emits Style(underline=False). The style string must keep the negation
    ("not underline"), never a bare "underline".
    """
    from rich.style import Style

    sample = (
        "# Title\n\n**bold** and *italic* with `inline` code\n\n"
        "```python\ndef foo():\n    return 1  # comment\n```\n\n"
        "| a | b |\n|---|---|\n| 1 | 2 |\n\n[link](http://x)\n"
    )
    fragments = markdown_fragments(sample)
    assert fragments
    for style, _ in fragments:
        if not style:
            continue
        Style.parse(style)  # raises on anything Rich cannot consume

    # Headings and links legitimately use underline; the regression is that code
    # tokens acquire it. Check the code fence content specifically.
    code_fragments = markdown_fragments("```python\ndef foo():\n    return 1\n```\n")
    code_styles = [style for style, _ in code_fragments]
    # The pygments theme disables underline explicitly; the negation must survive.
    assert any("not underline" in style for style in code_styles)
    # Every literal underline token must be preceded by "not" (rich splits attributes
    # into separate tokens, so check the token sequence, not the substring).
    for style in code_styles:
        tokens = style.split()
        for index, token in enumerate(tokens):
            if token == "underline":
                assert index > 0 and tokens[index - 1] == "not", style


def test_markdown_fragments_verbatim_content_with_brackets() -> None:
    """Content like lst[0] or [link] must survive verbatim -- markdown rendering does
    not parse Rich markup, so no injection issue."""
    frags = markdown_fragments("use `lst[0]` and [not-a-style] here\n")
    text = "".join(t for _, t in frags)
    assert "lst[0]" in text
    assert "[not-a-style]" in text


def test_live_area_reset_stream_clears_paragraph_state() -> None:
    live = LiveArea()
    live.feed_stream("abc\ndef")
    live.reset_stream()

    assert live.open_paragraph == []
    assert live.stream_pending == ""
    assert live.flush_paragraph() == ""


def test_live_area_mid_turn_flush_keeps_fence_state() -> None:
    """A prose flush before a tool call must not close an unterminated code fence: the
    blank line that follows would otherwise split the block in two."""
    live = LiveArea()
    live.feed_stream("```python\n")
    assert live.open_paragraph == ["```python"]

    flushed = live.flush_paragraph(close_fence=False)
    assert flushed == "```python\n"
    assert live.open_paragraph == []

    # Still inside the fence: a blank line does not emit a block.
    assert live.feed_stream("\n") == []
    assert live.feed_stream("x = 1\n") == []
    assert live.feed_stream("```\n\n") == ["x = 1\n```\n\n"]


# ---- consume-batch ordering: scrollback must read in event order -------------


def test_consume_batch_commits_prose_before_the_tool_that_followed_it() -> None:
    """The reported bug: prose streamed before a tool call stayed in the Live area until
    a blank line closed it, so the tool lines (committed immediately) appeared ABOVE
    their own preamble."""
    sink = _sink_for_batch()

    first = sink.handle_batch([TurnStarted(), TextDelta("Let me check git first.")])
    assert first == []  # still the open paragraph in the Live area

    second = sink.handle_batch(
        [
            ToolCallStarted(call_id="1", name="read_file", args_preview="{}"),
            ToolCallCompleted(call_id="1", name="read_file"),
        ]
    )
    # Prose is committed at once, then the finished call becomes a foldable item.
    assert [type(item).__name__ for item in second] == ["OutputChunk", "ToolCallItem"]
    prose = second[0]
    assert isinstance(prose, OutputChunk)
    assert prose.text == "Let me check git first.\n\n"
    assert second[1] == ToolCallItem(name="read_file", args_preview="{}", status="ok")

    third = sink.handle_batch([TextDelta("Done. Nothing to report."), TurnEnded()])
    third_text = [item.text for item in third if isinstance(item, OutputChunk)]
    assert third_text == ["Done. Nothing to report.\n"]
    assert sink.live.open_paragraph == []
    assert sink.active_tools == {}


def test_consume_batch_emits_one_item_per_tool_call() -> None:
    """Each tool call is its own foldable item (collapsed, one row in the log)."""
    sink = _sink_for_batch()
    calls: list[Any] = [TurnStarted()]
    for index in range(4):
        calls.append(ToolCallStarted(call_id=str(index), name="bash", args_preview="{}"))
        calls.append(ToolCallCompleted(call_id=str(index), name="bash"))
    calls.append(TurnEnded())

    items = sink.handle_batch(calls)

    assert len(items) == 4
    tool_items = [item for item in items if isinstance(item, ToolCallItem)]
    assert len(tool_items) == 4
    assert [item.name for item in tool_items] == ["bash"] * 4
    assert all(item.status == "ok" for item in tool_items)
    assert sink.active_tools == {}


def test_consume_batch_tool_item_precedes_resumed_prose() -> None:
    """The finished call is committed before the prose that follows it."""
    sink = _sink_for_batch()
    first = sink.handle_batch(
        [
            TurnStarted(),
            ToolCallStarted(call_id="1", name="read_file", args_preview="{}"),
            ToolCallCompleted(call_id="1", name="read_file"),
        ]
    )
    assert [type(item).__name__ for item in first] == ["ToolCallItem"]

    second = sink.handle_batch([TextDelta("The file says hi."), TurnEnded()])
    second_text = [item.text for item in second if isinstance(item, OutputChunk)]
    assert second_text == ["The file says hi.\n"]


def test_consume_batch_records_declined_tools() -> None:
    """A rejected confirmation settles the call (no hanging spinner) as declined."""
    sink = _sink_for_batch()
    items = sink.handle_batch(
        [
            TurnStarted(),
            ToolCallStarted(call_id="1", name="bash", args_preview="{}"),
            ToolCallCompleted(call_id="1", name="bash", is_error=True, outcome="declined"),
            TurnEnded(),
        ]
    )

    assert items == [ToolCallItem(name="bash", args_preview="{}", status="declined")]


def test_consume_batch_emits_thinking_before_the_answer() -> None:
    """A contiguous thinking run becomes one ThinkingItem ahead of the text it precedes."""
    sink = _sink_for_batch()
    items = sink.handle_batch(
        [
            TurnStarted(),
            TextDelta("thinking about it"),
            ThinkingDelta("step 1; "),
            ThinkingDelta("step 2"),
            TextDelta("answer"),
            TurnEnded(),
        ]
    )

    kinds = [type(item).__name__ for item in items]
    # Order: prose before the thinking, then the thinking block, then the answer.
    assert kinds == ["OutputChunk", "ThinkingItem", "OutputChunk"]
    prose = items[0]
    assert isinstance(prose, OutputChunk)
    assert prose.text == "thinking about it\n\n"
    assert items[1] == ThinkingItem("step 1; step 2")
    answer = items[2]
    assert isinstance(answer, OutputChunk)
    assert "answer" in answer.text


def test_tool_fold_formatting() -> None:
    from agent_code.presentation import format_tool_fold

    assert format_tool_fold([]) == ""
    assert format_tool_fold([("bash", "ok")]) == "✓ bash"
    assert format_tool_fold([("bash", "declined")]) == "⊘ bash (declined)"
    assert format_tool_fold([("read_file", "skipped")]) == "⊘ read_file (skipped)"
    assert (
        format_tool_fold([("bash", "ok"), ("bash", "ok"), ("read_file", "error")])
        == "✗ 3 tools: bash ×2, read_file (error)"
    )
    # Distinct names beyond the cap are elided, keeping the line terminal-width sized.
    elided = format_tool_fold([(f"t{index}", "ok") for index in range(9)])
    assert elided == "✓ 9 tools: t0, t1, t2, t3, t4, t5, …"


def test_live_area_clips_spinner_line_to_the_live_width() -> None:
    """An over-long spinner row is clipped instead of wrapping and height-jittering the Live area."""
    live = LiveArea()
    live.turn_active = True
    live.turn_started_at = 0.0
    live.active_tool = "a_very_long_tool_name_with_extra_words"

    for now in (0.0, 12.0, 75.0, 600.0):
        fragments = live.formatted(columns=20, now=now)
        assert len(fragments) == 2  # gap row + single spinner row
        spinner_line = fragments[1][1]
        assert cell_len(spinner_line) <= 20
        assert "\n" not in spinner_line

    # Changing back to a short activity name doesn't change the number of rows either.
    live.active_tool = None
    assert len(live.formatted(columns=20, now=0.0)) == 2


def test_live_area_formatted_renders_gap_spinner_tool_and_preview() -> None:
    """The Live window starts with one blank gap line, then the spinner."""
    live = LiveArea()
    live.turn_active = True
    live.turn_started_at = 1000.0
    live.active_tool = "bash"
    live.pending_preview = ["⏸ bash echo hi — waiting for approval"]
    live.feed_stream("streaming tail")

    fragments = live.formatted(columns=40, now=1005.0)
    assert fragments[0] == ("", "\n")  # exactly one blank separator line
    assert fragments[1][0] == "class:spinner"
    text = "".join(t for _, t in fragments)
    assert "bash · 5s" in text
    assert "⏸ bash echo hi" in text
    assert "esc to interrupt\n⏸ bash echo hi" in text
    assert "streaming tail" not in text

    # Each preview row is its own line rather than being concatenated on one row.
    live.pending_preview = ["first preview", "second preview"]
    preview_text = "".join(t for _, t in live.formatted(columns=40, now=1005.0))
    assert "first preview\nsecond preview" in preview_text

    # No spinner or gap is rendered while the turn is inactive.
    live.turn_active = False
    text2 = "".join(t for _, t in live.formatted(columns=40, now=1006.0))
    assert "· 6s" not in text2
    assert not text2.startswith("\n")


# ---- event_to_chunks: finished events -> scrollback chunks -------------------


def test_event_to_chunks_renders_wire_events() -> None:
    """REPL rendering policy: every non-streaming event is translated into an OutputChunk
    and the frontend decides the format."""
    chunks = event_to_chunks(Line("hello"))
    assert len(chunks) == 1
    assert chunks[0].text == "hello\n"

    styled = event_to_chunks(
        Line("styled", kind="warning", spans=(Span("styled", "muted"), Span("\n")))
    )
    assert styled[0].text == "styled\n"
    assert styled[0].spans == (Span("styled", "muted"), Span("\n"))

    progress = preview_lines(ToolCallProgress(call_id="c1", name="bash", text="line1\nline2"))
    assert progress == ["… bash: line1"]

    echo = event_to_chunks(PromptEcho("hi there"))
    assert echo[0].text == " \n ❯ hi there\n \n"  # render_user_prompt's dark-grey block

    done = event_to_chunks(ToolCallCompleted(call_id="1", name="read_file"))
    assert done[0].text == "✓ read_file\n"
    err = event_to_chunks(ToolCallCompleted(call_id="1", name="bash", is_error=True))
    assert "(error)" in err[0].text

    diff = event_to_chunks(DiffPreview(path="a.py", old="x\n", new="y\n"))
    assert len(diff) == 2
    assert diff[0].format == "plain"
    assert any(span.role == "detail.path" for span in diff[0].spans)
    assert "+y" in diff[1].text

    cmd = event_to_chunks(CommandPreview(command="echo hi"))
    assert "Command: echo hi" in cmd[0].text

    # Streaming/lifecycle events are not chunk translation's concern.
    assert event_to_chunks(TextDelta("half")) == []
    assert event_to_chunks(TurnStarted()) == []
    assert event_to_chunks(TurnEnded()) == []


def test_chunk_fragments_normalizes_plain_and_spans() -> None:
    from agent_code.presentation import style

    assert chunk_fragments(OutputChunk("plain\n")) == [("", "plain\n")]
    spanned = OutputChunk("x", spans=(Span("x", "accent"),))
    assert chunk_fragments(spanned) == [(style("accent"), "x")]


def test_cap_preview_lines_marks_the_elision() -> None:
    lines = [f"line {i}" for i in range(30)]
    capped = cap_preview_lines(lines, max_lines=5)
    assert capped[:5] == lines[:5]
    assert capped[5] == "... (25 lines omitted)"
    assert len(capped) == 6
    assert cap_preview_lines(["only"], max_lines=5) == ["only"]


def test_render_user_prompt_formats_prompt_blocks() -> None:
    from agent_code.coding_agent.modes.interactive.theme import PALETTE
    from agent_code.presentation import Span, chunk_fragments

    chunk = render_user_prompt("hello")
    assert chunk.format == "plain"
    assert chunk.full_width is True
    assert chunk.text == " \n ❯ hello\n \n"
    assert render_user_prompt("first\nsecond").text == " \n ❯ first\n   second\n \n"
    empty = render_user_prompt("")
    assert empty.format == "plain"
    assert empty.text == ""
    # Blank pad rows above and below carry the echo background so the prompt reads as a card.
    assert chunk.spans[0] == Span(" ", "prompt.echo")
    assert Span(" ❯ ", "prompt.echo.mark") in chunk.spans
    assert Span("hello", "prompt.echo") in chunk.spans
    fragments = chunk_fragments(chunk)
    assert (f"bold {PALETTE.accent} on {PALETTE.echo}", " ❯ ") in fragments
    assert (f"{PALETTE.fg} on {PALETTE.echo}", "hello") in fragments
    assert chunk.spans[-2] == Span(" ", "prompt.echo")
    assert chunk.spans[-1] == Span("\n")


def test_prompt_echo_and_live_spinner_have_exactly_one_blank_gap() -> None:
    """Prompt echo ends with one newline; the Live area adds one blank line."""
    chunk = render_user_prompt("hello")
    assert chunk.text.endswith("\n") and not chunk.text.endswith("\n\n")

    live = LiveArea()
    live.turn_active = True
    live.turn_started_at = 1000.0
    fragments = live.formatted(columns=80, now=1001.0)
    assert fragments[0] == ("", "\n")


def test_prompt_chunk_keeps_its_background_and_pads() -> None:
    """Prompt echoes carry their background style and pad to the commit width."""
    from agent_code.coding_agent.modes.interactive.theme import PALETTE

    chunk = render_user_prompt("hello")
    fragments = chunk_fragments(chunk)
    assert (f"bold {PALETTE.accent} on {PALETTE.echo}", " ❯ ") in fragments
    assert (f"{PALETTE.fg} on {PALETTE.echo}", "hello") in fragments

    padded = "".join(part for _, part in pad_full_width(fragments, 40))
    line = " ❯ hello"
    assert line + " " * (40 - len(line)) + "\n" in padded

    # >80 columns is the regression case for the offscreen Console's width=4096.
    wide = "".join(part for _, part in pad_full_width(fragments, 132))
    assert line + " " * (132 - len(line)) + "\n" in wide


def test_pad_full_width_accumulates_across_fragments() -> None:
    """Multiple styled fragments on one visual line produce one padded line."""
    padded = pad_full_width(
        [("bold", "> "), ("white on #444444", "hello"), ("", "\n")],
        columns=20,
    )
    text = "".join(part for _, part in padded)
    assert text == "> hello" + " " * (20 - len("> hello")) + "\n"
    assert text.count("\n") == 1


def test_pad_full_width_expands_tabs_and_skips_overwide_lines() -> None:
    """Tabs count as real columns; over-wide lines are left alone."""
    tabbed = pad_full_width([("style", "a\tb\n")], columns=20)
    tab_text = "".join(part for _, part in tabbed)
    assert "\t" not in tab_text
    assert tab_text == "a       b" + " " * (20 - len("a       b")) + "\n"

    wide = pad_full_width([("style", "x" * 30 + "\n")], columns=20)
    assert "".join(part for _, part in wide) == "x" * 30 + "\n"


def _max_line_width(fragments: list[tuple[str, str]]) -> int:
    """Widest visual line in a fragment list, in terminal cells."""
    return max(cell_len(line) for line in "".join(t for _, t in fragments).split("\n"))


def test_markdown_wraps_at_the_requested_width() -> None:
    """Markdown is hard-wrapped by Rich, so the wrap width must be the terminal's.

    Regression: markdown_fragments used a fixed 100 columns, so a wider terminal got
    prose that stopped short of the right edge and a narrower one wrapped early.
    """
    prose = " ".join(["word"] * 200) + "\n"

    narrow = chunk_fragments(OutputChunk(prose, format="markdown"), 60)
    wide = chunk_fragments(OutputChunk(prose, format="markdown"), 120)

    assert _max_line_width(narrow) <= 60
    assert _max_line_width(wide) <= 120
    assert _max_line_width(wide) > 100  # it really used the wider target
    narrow_text = "".join(t for _, t in narrow)
    wide_text = "".join(t for _, t in wide)
    assert narrow_text.count("\n") > wide_text.count("\n")

    # Callers without a terminal width keep the deterministic fallback.
    default = chunk_fragments(OutputChunk(prose, format="markdown"))
    assert _max_line_width(default) <= 100


def test_commit_renders_at_the_passed_width() -> None:
    """The commit renderer wraps markdown and pads prompts at the width it is given."""
    from agent_code.presentation import chunk_to_text

    prose = " ".join(["word"] * 200) + "\n"
    rendered = chunk_to_text(OutputChunk(prose, format="markdown"), width=72)
    widths = [cell_len(line) for line in rendered.plain.split("\n")]
    assert max(widths) <= 72
    assert max(widths) > 40  # wrapped at 72, not at the 100-column fallback

    prompt = chunk_to_text(render_user_prompt("hi"), width=33)
    bar = [line for line in prompt.plain.split("\n") if "hi" in line][0]
    line = " ❯ hi"
    assert bar == line + " " * (33 - len(line))


def test_live_tail_truncates_by_display_width() -> None:
    """Wide text is cut by cells, not characters, so the Live window keeps one row."""
    assert fit_width("abc", 10) == "abc"
    assert fit_width("中文中文", 5) == "中文"  # 4 cells fit, a third char would make 6
    assert fit_width("中文" * 20, 7) == "中文中"
    assert cell_len(fit_width("中文" * 20, 7)) <= 7
    assert fit_width("anything", 0) == ""


def test_console_wire_sink_writes_a_styled_transcript() -> None:
    """One-shot output also feeds a TranscriptSink, so --continue can replay it."""
    from agent_code.coding_agent.modes.print_mode import _ConsoleWireSink

    chunks: list[TranscriptItem] = []
    sink = _ConsoleWireSink(chunks.append)
    sink.send([TurnStarted(), TextDelta("**hi**"), TextDelta("\n\n"), TurnEnded()])

    texts = [item.text for item in chunks if isinstance(item, OutputChunk)]
    assert texts == ["**hi**\n\n"]
    prose = next(item for item in chunks if isinstance(item, OutputChunk))
    assert prose.format == "markdown"


def test_transcript_prompt_style_survives_resume(tmp_path: Path) -> None:
    """Transcript fragments round-trip through JSONL and still render on replay."""
    from agent_code.coding_agent import Session

    session = Session.create(tmp_path)
    session.append_transcript(render_user_prompt("hello"))
    resumed = Session.load_by_id(tmp_path, session.session_id)

    assert resumed is not None
    chunk = resumed.transcript_chunks[0]
    assert chunk.full_width is True
    padded = "".join(part for _, part in pad_full_width(chunk_fragments(chunk), 40))
    line = " ❯ hello"
    assert line + " " * (40 - len(line)) + "\n" in padded


# ---- prompt request rendering and option building ---------------------------


def test_prompt_request_helpers_build_confirm_options() -> None:
    options_no, default_no = build_prompt_options(
        {"type": "confirm", "message": "Run?", "default": False}
    )
    assert [key for key, _ in options_no] == ["y", "n"]
    assert default_no == 1

    _, default_yes = build_prompt_options({"type": "confirm", "message": "Run?", "default": True})
    assert default_yes == 0


def test_prompt_request_helpers_build_choice_options() -> None:
    options, default_idx = build_prompt_options(
        {"type": "choice", "question": "Pick one", "labels": ["A", "B"], "default": 1}
    )
    assert options == [("1", "A"), ("2", "B"), ("0", "Skip / Other")]
    assert default_idx == 1


def test_prompt_request_helpers_render_bottom_prompt_text() -> None:
    confirm_request = {"type": "confirm", "message": "Run this command?", "default": False}
    assert format_prompt_preview(confirm_request) == ""
    assert format_prompt_question(confirm_request) == "Run this command?"

    choice_request = {
        "type": "choice",
        "question": "Pick one",
        "labels": ["A", "B"],
        "default": 0,
    }
    assert format_prompt_preview(choice_request) == ""
    assert format_prompt_question(choice_request) == "Pick one"


def test_prompt_request_helpers_render_detail_field() -> None:
    """The detail field (diff / command) is the Live-area content, below the question."""
    request = {
        "type": "confirm",
        "message": "Apply this edit to a.py?",
        "default": False,
        "detail": "--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-hello\n+hi",
    }
    assert format_prompt_preview(request) == ("--- a/a.py\n+++ b/a.py\n@@ -1 +1 @@\n-hello\n+hi\n")
    assert "Apply this edit" not in format_prompt_preview(request)


def test_prompt_request_helpers_render_header_before_detail() -> None:
    """The approval header survives alongside the detail in the Live area preview."""
    request = {
        "type": "confirm",
        "message": "Run this command?",
        "default": False,
        "header": "⏸ bash echo hi — waiting for approval",
        "detail": "echo hi",
    }
    assert format_prompt_preview(request) == ("⏸ bash echo hi — waiting for approval\necho hi\n")


def test_prompt_request_helpers_render_body_field() -> None:
    """body (e.g. the rendered plan panel) is the Live-area content, below the question."""
    request = {
        "type": "confirm",
        "message": "Approve this plan and exit plan mode?",
        "default": False,
        "body": "╭─ Plan ─╮\n│ do it  │\n╰────────╯",
    }
    assert format_prompt_preview(request) == "╭─ Plan ─╮\n│ do it  │\n╰────────╯\n"


# ---- slash ------------------------------------------------------------------


def test_sessions_slash_returns_renderable_message(tmp_path: Path, capsys: Any) -> None:
    result = dispatch_slash(
        "/sessions",
        SlashContext(
            cwd=tmp_path,
            permission_mode="default",
            model="test-model",
            provider="test-provider",
            session_id=None,
        ),
    )

    captured = capsys.readouterr()
    assert captured.out == ""
    assert result.handled is True
    assert result.message == "No sessions found."
    assert result.spans == (Span("No sessions found.", "help.description"),)


def test_sessions_slash_with_records_returns_text(tmp_path: Path) -> None:
    """A non-empty /sessions result must be text, not a Rich Table.

    The REPL sink stores ``str(result.message)``, so returning the Table object made
    the scrollback print ``<rich.table.Table object at 0x...>`` -- both frontends now
    get the rendered text.
    """
    from agent_code.coding_agent import Session

    session = Session.create(tmp_path)
    result = dispatch_slash(
        "/sessions",
        SlashContext(
            cwd=tmp_path,
            permission_mode="default",
            model="test-model",
            provider="test-provider",
            session_id=None,
        ),
    )

    assert result.handled is True
    assert isinstance(result.message, str)
    assert "<rich.table" not in result.message
    assert session.session_id in result.message
    assert "last updated" in result.message
    # The rendered table survives the REPL's str() unchanged (no repr leak).
    assert str(result.message) == result.message
    assert len(result.message.splitlines()) >= 4


def test_slash_completer_suggests_command_prefixes() -> None:
    suggestions = SlashCompleter().suggestions("/he")

    assert [s.insert for s in suggestions] == ["/help"]
    assert suggestions[0].meta == "show all available slash commands"


def test_slash_completer_prefix_first_contains_fallback() -> None:
    """Two-tier matching: prefix hits rank before contains hits. "/ex" lists /exit
    (prefix) before /context (contains); a mid-word typo "/ELP" still finds /help
    via the contains fallback."""
    completer = SlashCompleter()

    ex_names = [s.insert for s in completer.suggestions("/ex")]
    assert ex_names.index("/exit") < ex_names.index("/context")

    assert [s.insert for s in completer.suggestions("/ELP")] == ["/help"]


def test_slash_completer_ignores_non_command_input() -> None:
    completer = SlashCompleter()

    assert completer.suggestions("hello") == []
    assert completer.suggestions("/loop ") == []


# ---- bottom status bar ------------------------------------------------------


def test_status_info_shows_mode_model_and_provider() -> None:
    from agent_code.coding_agent.modes.interactive.chrome.status import (
        StatusInfoView,
        status_info_fragments,
    )

    view = StatusInfoView(permission_mode="plan", model="mock", provider="demo")
    fragments = status_info_fragments(view)
    assert "".join(text for _style, text in fragments) == "plan · mock demo"


def test_bottom_toolbar_shows_context_usage() -> None:
    """With a context snapshot the bottom line gains compact token/percent usage; hot styling at threshold."""
    from agent_code.coding_agent.modes.interactive.chrome.status import (
        ContextView,
        StatusInfoView,
        StatusView,
        bottom_toolbar,
    )

    info = StatusInfoView(permission_mode="default", model="mock")
    view = StatusView(info=info, context=ContextView(estimated_tokens=42_000, usage_ratio=0.42))
    fragments = bottom_toolbar(view)
    text = "".join(t for _s, t in fragments)
    assert "42.0K (42%)" in text
    assert all("ctx.hot" not in s for s, _t in fragments)
    # Each segment carries its own semantic style token.
    assert any("seg.ctx" in s for s, _t in fragments)

    # At/above the critical threshold the segment switches to the warning style.
    hot_view = StatusView(
        info=info,
        context=ContextView(estimated_tokens=95_000, usage_ratio=0.95),
    )
    hot = bottom_toolbar(hot_view)
    assert "95.0K (95%)" in "".join(t for _s, t in hot)
    assert any("ctx.critical" in s for s, _t in hot)


def test_status_info_mode_segment_tint_tracks_permission_mode() -> None:
    """Every permission mode uses the blue mode accent."""
    from agent_code.coding_agent.modes.interactive.chrome.status import (
        StatusInfoView,
        render_status_info,
        status_info_fragments,
    )
    from agent_code.coding_agent.modes.interactive.theme import PALETTE

    for mode, token in [
        ("default", "mode.default"),
        ("plan", "mode.plan"),
        ("fullAccess", "mode.full"),
    ]:
        info = StatusInfoView(permission_mode=mode, model="mock")
        assert any(token in s for s, _t in status_info_fragments(info)), mode
        rendered = render_status_info(info)
        assert any(PALETTE.blue in str(span.style) for span in rendered.spans), mode


def test_bottom_toolbar_omits_context_without_budget() -> None:
    """No context snapshot -> no context segment, no misleading zero."""
    from agent_code.coding_agent.modes.interactive.chrome.status import (
        StatusInfoView,
        StatusView,
        bottom_toolbar,
    )

    view = StatusView(info=StatusInfoView(permission_mode="default", model="mock"))
    text = "".join(t for _s, t in bottom_toolbar(view))
    assert "tokens" not in text
    assert "K (" not in text


def test_status_presenter_maps_runtime_state_and_context_budget(tmp_path: Path) -> None:
    from agent_code.coding_agent import ContextBudget
    from agent_code.coding_agent.modes.interactive.presenters.status_presenter import (
        StatusPresenter,
    )

    state = RuntimeState(permission_mode="plan", model="model-x", provider="prov")
    budget = ContextBudget(window_tokens=100_000)
    budget.reset(42_000)
    state.context_budget = budget
    presenter = StatusPresenter(state, tmp_path)
    view = presenter.view(80)
    assert view.info.permission_mode == "plan"
    assert view.info.model == "model-x"
    assert view.info.provider == "prov"
    assert view.cwd == tmp_path
    assert view.context is not None
    assert view.context.estimated_tokens == 42_000
    assert abs(view.context.usage_ratio - 0.42) < 1e-9


async def test_status_presenter_view_for_width_reschedules_stale_git(tmp_path: Path) -> None:
    from agent_code.coding_agent.modes.interactive.chrome.status import GitInfo
    from agent_code.coding_agent.modes.interactive.presenters.status_presenter import (
        StatusPresenter,
    )

    calls: list[Path | None] = []

    def probe(cwd: Path | None) -> GitInfo:
        calls.append(cwd)
        return GitInfo(branch=f"b{len(calls)}")

    presenter = StatusPresenter(
        RuntimeState(permission_mode="default", model="mock"),
        tmp_path,
        git_ttl=0.01,
        git_probe=probe,
    )
    try:
        presenter.view_for_width(80)
        for _ in range(100):
            await asyncio.sleep(0.005)
            if calls:
                break
        assert calls == [tmp_path]
        await asyncio.sleep(0.03)
        presenter.view_for_width(80)
        for _ in range(100):
            await asyncio.sleep(0.005)
            if len(calls) == 2 and presenter.view().git.branch == "b2":
                break
        assert len(calls) == 2
        assert presenter.view().git.branch == "b2"
    finally:
        presenter.close()


async def test_status_presenter_probes_git_asynchronously(tmp_path: Path) -> None:
    """Git probing is scheduled off the synchronous refresh path and updates the snapshot."""
    from agent_code.coding_agent.modes.interactive.chrome.status import GitInfo
    from agent_code.coding_agent.modes.interactive.presenters.status_presenter import (
        StatusPresenter,
    )

    state = RuntimeState(permission_mode="default", model="mock")
    calls: list[Path | None] = []

    def probe(cwd: Path | None) -> GitInfo:
        calls.append(cwd)
        return GitInfo(branch="main", dirty=True)

    presenter = StatusPresenter(state, tmp_path, git_probe=probe)
    try:
        presenter.refresh()
        assert calls == []
        for _ in range(100):
            await asyncio.sleep(0.01)
            if presenter.view().git.branch:
                break
        assert calls == [tmp_path]
        view = presenter.view()
        assert view.git.branch == "main"
        assert view.git.dirty is True
    finally:
        presenter.close()
