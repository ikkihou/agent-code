from __future__ import annotations

import os
from pathlib import Path

from agent_code.coding_agent import Session
from agent_code.presentation import OutputChunk, Span, ThinkingItem, ToolCallItem


def test_transcript_roundtrip(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    session.append_transcript(OutputChunk("first line\n"))
    # Prompt echoes carry semantic spans; resume replay must get them back intact.
    styled = OutputChunk(
        "\n\n> styled\n",
        spans=(Span("> styled", "prompt.echo"),),
        full_width=True,
    )
    session.append_transcript(styled)

    chunks = session.transcript_chunks

    assert chunks == [
        OutputChunk("first line\n"),
        styled,
    ]


def test_transcript_empty_when_missing(tmp_path: Path) -> None:
    session = Session.create(tmp_path)

    assert session.transcript_chunks == []


def test_transcript_skips_empty_and_bad_lines(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    session.append_transcript(OutputChunk(""))
    session.append_transcript(OutputChunk("kept\n"))
    # Hand-write a bad JSON line to verify reads skip it instead of raising.
    with session.transcript_path.open("a", encoding="utf-8") as f:
        f.write("{not valid json}\n")

    assert [c.text for c in session.transcript_chunks] == ["kept\n"]


def test_resumed_session_reads_existing_transcript(tmp_path: Path) -> None:
    created = Session.create(tmp_path)
    created.append_transcript(OutputChunk("hello\n"))

    resumed = Session.load_by_id(tmp_path, created.session_id)

    assert resumed is not None
    assert resumed.resumed is True
    assert resumed.transcript_chunks == [OutputChunk("hello\n")]


def test_load_latest_ignores_newer_transcript_sidecar(tmp_path: Path) -> None:
    """A transcript sidecar is not a session, even when its mtime is newer."""
    from agent_code.coding_agent.core.session_manager import _session_summaries

    session = Session.create(tmp_path)
    messages = [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]
    session.append_messages(messages)
    session.append_transcript(OutputChunk("\n\n> hello\n"))

    now = session.transcript_path.stat().st_mtime
    os.utime(session.file_path, (now - 10, now - 10))
    os.utime(session.transcript_path, (now + 10, now + 10))

    latest = Session.load_latest(tmp_path)

    assert latest is not None
    assert latest.session_id == session.session_id
    assert latest.file_path == session.file_path
    assert latest.history == messages
    assert [summary[0] for summary in _session_summaries(tmp_path)] == [session.session_id]


def test_load_by_id_rejects_path_traversal(tmp_path: Path) -> None:
    outside = tmp_path / "outside.jsonl"
    outside.write_text('{"role": "user", "content": "secret"}\n', encoding="utf-8")
    assert Session.load_by_id(tmp_path, "../outside") is None
    assert Session.load_by_id(tmp_path, "..") is None
    assert Session.load_by_id(tmp_path, "x/outside") is None


def test_history_skips_lines_without_role_or_content(tmp_path: Path) -> None:
    """A non-message record (or garbage line) in a session file must not break resume:
    history skips it instead of raising KeyError."""
    session = Session.create(tmp_path)
    with session.file_path.open("a", encoding="utf-8") as f:
        f.write('{"role": "user", "content": "hello"}\n')
        f.write('{"kind": "checkpoint", "data": 1}\n')  # no role/content
        f.write("not json at all\n")
        f.write('{"role": "assistant", "content": "hi"}\n')

    assert session.history == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "hi"},
    ]


def test_history_empty_when_file_missing(tmp_path: Path) -> None:
    """A deleted session file yields an empty history, not FileNotFoundError."""
    session = Session.create(tmp_path)
    session.file_path.unlink()

    assert session.history == []


def test_preferences_roundtrip_across_resume(tmp_path: Path) -> None:
    """Permission mode and model survive a resume/continue load."""
    created = Session.create(tmp_path)
    created.save_preferences(permission_mode="plan", model="mock-model")

    resumed = Session.load_by_id(tmp_path, created.session_id)

    assert resumed is not None
    assert resumed.preferences == {"permission_mode": "plan", "model": "mock-model"}


def test_preferences_latest_record_wins_and_skips_unchanged(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    session.save_preferences(permission_mode="default", model="a")
    session.save_preferences(permission_mode="plan", model="b")
    session.save_preferences(permission_mode="plan", model="b")

    lines = session.file_path.read_text(encoding="utf-8").splitlines()
    assert len(lines) == 2
    assert session.preferences == {"permission_mode": "plan", "model": "b"}
    assert session.history == []


def test_preferences_none_for_legacy_session(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    session.append_messages([{"role": "user", "content": "hello"}])

    assert session.preferences is None


def test_structured_transcript_roundtrip(tmp_path: Path) -> None:
    """The sidecar keeps thinking/tool structure (and tool detail) across a resume."""
    session = Session.create(tmp_path)
    session.append_transcript(OutputChunk("text\n"))
    thinking = ThinkingItem("pondering", duration=1.5)
    session.append_transcript(thinking)
    tool = ToolCallItem(
        name="bash",
        args_preview='{"command": "ls"}',
        status="ok",
        args_full='{"command": "ls -la"}',
        result="a.txt",
    )
    session.append_transcript(tool)

    assert session.transcript_items == [OutputChunk("text\n"), thinking, tool]
    # The flat view stays text-only for callers that only want plain chunks.
    assert session.transcript_chunks == [OutputChunk("text\n")]


def test_legacy_flat_transcript_record_reads_as_text(tmp_path: Path) -> None:
    """A record written before the structured sidecar (no ``kind``) is a text chunk."""
    session = Session.create(tmp_path)
    with session.transcript_path.open("a", encoding="utf-8") as f:
        f.write('{"text": "legacy\\n", "format": "plain"}\n')

    assert session.transcript_items == [OutputChunk("legacy\n")]


def test_list_sessions_extracts_preview_and_resolves_by_prefix_or_latest(
    tmp_path: Path,
) -> None:
    from agent_code.coding_agent import format_session_label, list_sessions

    first = Session.create(tmp_path)
    first.append_messages(
        [
            {"role": "user", "content": "fix the authentication bug\nin login.py"},
            {"role": "assistant", "content": "done"},
        ]
    )
    second = Session.create(tmp_path)
    second.append_messages([{"role": "user", "content": "second session prompt"}])

    now = second.file_path.stat().st_mtime
    os.utime(first.file_path, (now - 10, now - 10))
    os.utime(second.file_path, (now + 10, now + 10))

    summaries = list_sessions(tmp_path)
    assert [s.session_id for s in summaries] == [second.session_id, first.session_id]
    assert summaries[1].preview == "fix the authentication bug in login.py"
    assert summaries[1].message_count == 2

    label = format_session_label(summaries[1], current_id=first.session_id)
    assert "(current)" in label
    assert "2 msgs" in label
    assert "fix the authentication bug in login.py" in label

    resolved_latest = Session.resolve(tmp_path, "latest")
    assert resolved_latest is not None and resolved_latest.session_id == second.session_id

    resolved_exact = Session.resolve(tmp_path, first.session_id)
    assert resolved_exact is not None and resolved_exact.session_id == first.session_id

    resolved_prefix = Session.resolve(tmp_path, first.session_id[:6])
    if first.session_id[:6] != second.session_id[:6]:
        assert resolved_prefix is not None and resolved_prefix.session_id == first.session_id

    assert Session.resolve(tmp_path, "nonexistent") is None


def test_replay_items_falls_back_to_history_when_sidecar_missing(tmp_path: Path) -> None:
    session = Session.create(tmp_path)
    session.append_messages(
        [
            {"role": "user", "content": "hello from history"},
            {"role": "assistant", "content": "reply from history"},
        ]
    )

    items = session.replay_items()
    assert len(items) == 2
    assert isinstance(items[0], OutputChunk) and "hello from history" in items[0].text
    assert isinstance(items[1], OutputChunk) and "reply from history" in items[1].text


def test_session_concurrent_message_and_preference_writes_do_not_corrupt_jsonl(
    tmp_path: Path,
) -> None:
    import threading

    session = Session.create(tmp_path)
    errors: list[Exception] = []

    def write_messages() -> None:
        try:
            for i in range(40):
                session.append_messages([{"role": "user", "content": f"msg-{i}"}])
                session.append_transcript(OutputChunk(f"chunk-{i}\n"))
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    def write_prefs() -> None:
        try:
            modes = ("default", "plan", "fullAccess")
            for i in range(40):
                session.save_preferences(permission_mode=modes[i % 3], model=f"model-{i}")
                _ = session.history
        except Exception as exc:  # pragma: no cover
            errors.append(exc)

    t1 = threading.Thread(target=write_messages)
    t2 = threading.Thread(target=write_prefs)
    t1.start()
    t2.start()
    t1.join(timeout=5)
    t2.join(timeout=5)

    assert not errors
    assert len(session.history) == 40
    assert len(session.transcript_items) == 40
    assert session.preferences == {"permission_mode": "default", "model": "model-39"}
