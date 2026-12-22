"""Tests for REPL input ergonomics: @file mention completion and paste placeholdering.

Pure-function tests: the completer is exercised through its frontend-agnostic
``suggestions(text)`` API (no live app), and the paste cache / key-binding logic
through direct calls.
"""

from __future__ import annotations

from pathlib import Path

from agent_code.coding_agent import default_slash_registry
from agent_code.coding_agent.modes.interactive.input.completer import (
    CompletionSource,
    FileMentionCompleter,
)
from agent_code.coding_agent.modes.interactive.input.history import PromptHistory
from agent_code.coding_agent.modes.interactive.input.paste import (
    PASTE_PLACEHOLDER_LINES,
    PasteCache,
    is_oversized_paste,
    normalize_newlines,
)
from agent_code.coding_agent.modes.interactive.input.paste_burst import PasteBurst


def _make_tree(tmp_path: Path) -> Path:
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "main.py").write_text("print('hi')\n", encoding="utf-8")
    (tmp_path / "src" / "util").mkdir()
    (tmp_path / "src" / "util" / "helper.py").write_text("x = 1\n", encoding="utf-8")
    (tmp_path / "readme.md").write_text("doc\n", encoding="utf-8")
    (tmp_path / ".gitignore").write_text("ignored/\n", encoding="utf-8")
    (tmp_path / "ignored").mkdir()
    (tmp_path / "ignored" / "secret.py").write_text("x\n", encoding="utf-8")
    (tmp_path / "node_modules").mkdir()
    (tmp_path / "node_modules" / "lib.py").write_text("x\n", encoding="utf-8")
    return tmp_path


def _completions(completer: FileMentionCompleter, text: str) -> list[str]:
    return [s.insert for s in completer.suggestions(text)]


# ---- @file mention completion ----------------------------------------------


def test_mention_completes_basename_substring(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    hits = _completions(completer, "please read @main")

    assert hits == ["src/main.py"]


def test_mention_fuzzy_subsequence(tmp_path: Path) -> None:
    """kimi-style subsequence fuzzy: 'mntxt' finds readme.md via its basename."""
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    # Subsequence over the basename.
    assert "readme.md" in _completions(completer, "@rmd")
    # Skipped separator still matches as subsequence across the path ("@"->"/"
    # elision: "srcmain" matches "src/main.py").
    assert "src/main.py" in _completions(completer, "@srcmain")
    # A character absent from the path in order -> no match.
    assert _completions(completer, "@zzzzz") == []


def test_mention_ranks_basename_prefix_first(tmp_path: Path) -> None:
    """A basename prefix match outranks a fuzzy path match for the same query."""
    root = _make_tree(tmp_path)
    (root / "main.c").write_text("x\n", encoding="utf-8")
    (root / "src" / "dominos").mkdir(parents=True)
    (root / "src" / "dominos" / "main.txt").write_text("x\n", encoding="utf-8")
    completer = FileMentionCompleter(root)

    hits = _completions(completer, "@main")

    # Tier 0 (basename prefix) before tier 1 (basename contains) before tier 2
    # (path subsequence).
    assert hits[:2] == ["main.c", "src/main.py"]
    assert "src/dominos/main.txt" in hits


def test_mention_guard_does_not_trigger_on_emails(tmp_path: Path) -> None:
    """An '@' embedded in an identifier (email, decorator-ish text) is not a mention."""
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    assert _completions(completer, "mail me at user@example.com") == []
    assert _completions(completer, "price is 5@3") == []


def test_mention_completed_file_short_circuits(tmp_path: Path) -> None:
    """Once the fragment names an existing file, completion stops (mention done)."""
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    assert _completions(completer, "read @readme.md") == []
    # A prefix that is not yet a file still completes.
    assert _completions(completer, "read @readme.m") == ["readme.md"]


def test_mention_fragment_with_space_does_not_trigger(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    # The fragment after @ runs to whitespace; "@read me" leaves "me" as the last
    # word, which is not an @-word, so nothing fires.
    assert _completions(completer, "read @read me") == []


def test_mention_empty_query_lists_tree(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    hits = _completions(completer, "@")

    assert "readme.md" in hits
    assert "src/" in hits


def test_mention_respects_gitignore_and_skip_dirs(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    hits = _completions(completer, "@")

    assert not any("secret" in hit for hit in hits)  # .gitignore'd
    assert not any("node_modules" in hit for hit in hits)  # skip dir


def test_mention_with_path_separator_matches_full_path(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    hits = _completions(completer, "see @util/help")

    assert hits == ["src/util/helper.py"]


def test_mention_mid_sentence_and_no_trigger(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    # Mid-line mention after other words still fires.
    assert _completions(completer, "fix @read") == ["readme.md"]
    # No @ word -> no completions.
    assert _completions(completer, "plain words here") == []


def test_mention_caches_scan(tmp_path: Path) -> None:
    """Two completions within the TTL reuse one filesystem walk."""
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)
    _completions(completer, "@brand")

    first_cache_time = completer._cache_at
    (tmp_path / "brand_new.py").write_text("x\n", encoding="utf-8")
    hits = _completions(completer, "@brand")

    assert hits == []  # the fresh file is not visible until the TTL expires
    assert completer._cache_at == first_cache_time


def test_mention_short_query_lists_top_level_only(tmp_path: Path) -> None:
    """ "@a" (short, no slash) lists top-level entries: instant first keystroke."""
    root = _make_tree(tmp_path)
    (root / "src" / "aardvark.txt").write_text("x\n", encoding="utf-8")
    completer = FileMentionCompleter(root)

    hits = _completions(completer, "@a")

    assert "readme.md" in hits  # top-level basename match
    assert "src/aardvark.txt" not in hits  # deep paths stay out of the short query


def test_mention_directory_completion_keeps_trailing_slash(tmp_path: Path) -> None:
    root = _make_tree(tmp_path)
    completer = FileMentionCompleter(root)

    assert _completions(completer, "@read") == ["readme.md"]
    hits = _completions(completer, "@src/u")
    # The directory completes with a trailing slash; the file inside it also matches
    # ("util" appears in its path), which is intentional -- the menu offers both.
    assert hits[0] == "src/util/"
    assert "src/util/helper.py" in hits


# ---- paste placeholdering ---------------------------------------------------


def test_oversized_paste_threshold() -> None:
    limit = PASTE_PLACEHOLDER_LINES
    assert not is_oversized_paste("one line")
    assert not is_oversized_paste("a\nb\nc")  # exactly 3 lines, tiny
    assert not is_oversized_paste("\n".join(f"l{i}" for i in range(limit)))
    assert is_oversized_paste("\n".join(f"l{i}" for i in range(limit + 1)))
    # Windows console pastes use CR or CRLF line endings.
    assert is_oversized_paste("\r".join(f"l{i}" for i in range(limit + 1)))
    assert is_oversized_paste("\r\n".join(f"l{i}" for i in range(limit + 1)))
    assert not is_oversized_paste("\r".join(f"l{i}" for i in range(limit)))


def test_paste_cache_normalizes_cr_line_endings() -> None:
    cache = PasteCache()
    content = "\r\n".join(f"line {i}" for i in range(40))
    token = cache.register(content)

    assert token == "[Pasted text #1 +40 lines]"
    assert cache.expand(token) == "\n".join(f"line {i}" for i in range(40))
    assert normalize_newlines("a\r\nb\rc\n") == "a\nb\nc\n"


def test_paste_cache_register_and_expand_roundtrip() -> None:
    cache = PasteCache()
    content = "\n".join(f"line {i}" for i in range(50))
    token = cache.register(content)

    assert token == f"[Pasted text #1 +{content.count(chr(10)) + 1} lines]"

    submitted = f"look at this: {token}\nthanks"
    expanded = cache.expand(submitted)

    assert expanded == f"look at this: {content}\nthanks"


def test_paste_cache_multiple_entries_and_unknown_token() -> None:
    cache = PasteCache()
    t1 = cache.register("\n".join("a" for _ in range(40)))
    t2 = cache.register("\n".join("b" for _ in range(40)))

    expanded = cache.expand(f"{t1} and {t2} and [Pasted text #99 +1 lines]")

    assert "a\na" in expanded and t1 not in expanded
    assert "b\nb" in expanded and t2 not in expanded
    assert "[Pasted text #99 +1 lines]" in expanded  # hand-typed token passes through


def test_paste_cache_truncates_huge_content() -> None:
    cache = PasteCache()
    content = "x" * 300_000
    token = cache.register(content)
    expanded = cache.expand(token)

    assert len(expanded) < 300_000
    assert "truncated" in expanded


def test_paste_burst_coalesces_rapid_keys_and_normalizes_crlf() -> None:
    burst = PasteBurst(gap_s=0.02)
    burst.remember_key(1.0, (0, 0), (0, 1), "a")
    assert burst.is_in_burst(1.01)
    assert not burst.is_in_burst(1.05)

    last = burst.take_last_key()
    assert last is not None and burst.begin_from_last_key(last)
    burst.append_raw("b")
    burst.append_raw("\r")
    burst.append_raw("\n")
    burst.append_raw("c")
    assert burst.is_active
    assert burst.take() == ((0, 0), "ab\nc")
    assert not burst.is_active


def test_prompt_history_preserves_draft_and_recalls_entries() -> None:
    history = PromptHistory()
    history.record("first")
    history.record("second")
    history.record("second")

    assert history.previous("draft") == "second"
    assert history.previous("") == "first"
    assert history.previous("") == "first"
    assert history.next() == "second"
    assert history.next() == "draft"
    assert history.next() is None


def test_prompt_key_router_precedence_and_fallbacks() -> None:
    from typing import Any, cast

    from agent_code.coding_agent.modes.interactive.input.key_router import PromptKeyRouter
    from agent_code.coding_agent.modes.interactive.input.prompt import PromptInput

    events: list[Any] = []

    class _FakePrompt:
        Submitted = PromptInput.Submitted
        text = "hello"

        def recall_previous_history(self) -> bool:
            events.append("history_prev")
            return False

        def recall_next_history(self) -> bool:
            return False

        def post_message(self, message: PromptInput.Submitted) -> None:
            events.append(("post", message.text))

        def insert(self, text: str) -> None:
            events.append(("insert", text))

    class _Modal:
        is_active = True

        def handle_key(self, key: str) -> bool:
            events.append(("modal", key))
            return key != "x"

    class _Completion:
        def handle_key(self, key: str) -> bool:
            events.append(("completion", key))
            return key == "tab"

    prompt = cast(PromptInput, cast(Any, _FakePrompt()))
    router = PromptKeyRouter(
        prompt,
        modal=_Modal(),
        completion=_Completion(),
        on_steer=lambda: events.append("steer"),
    )

    assert router.intercept_before_text("y") is True
    assert events[-1] == ("modal", "y")
    assert router.intercept_before_text("x") is False
    events.clear()
    assert router.handle_key("tab") is True
    assert events == [("completion", "tab")]
    events.clear()
    assert router.handle_key("enter") is True
    assert events == [("completion", "enter"), ("post", "hello")]
    events.clear()
    assert router.handle_key("ctrl+j") is True
    assert events == ["steer"]
    events.clear()
    assert router.handle_key("alt+enter") is True
    assert events == [("insert", "\n")]


def test_completion_source_requires_thread_matches_mention_fallback(tmp_path: Path) -> None:
    source = CompletionSource(default_slash_registry(), tmp_path)
    assert source.requires_thread("/he") is False
    assert source.requires_thread("/resume abc") is True
    assert source.requires_thread("/resume foo @bar") is True
    assert source.requires_thread("plain words") is False
