"""Frontend-agnostic input completers for slash commands, ``/resume``, and ``@file`` mentions."""

from __future__ import annotations

import asyncio
import os
import time
from dataclasses import dataclass
from pathlib import Path

from ....core.filesystem import SkipPolicy, load_gitignore, should_skip
from ....core.session_manager import SessionSummary, format_session_label, list_sessions
from ....core.slash import SlashRegistry, default_slash_registry

_FILE_SCAN_TTL = 1.0
_SESSION_LIST_TTL = 2.0
_MAX_MENTION_FILES = 2000
_MAX_MENTION_RESULTS = 32
_TRIGGER_GUARDS: frozenset[str] = frozenset((".", "-", "_", "`", "'", '"', ":", "@", "#", "~"))
_TOP_LEVEL_MAX_QUERY = 3


@dataclass(frozen=True)
class Suggestion:
    """Single autocomplete candidate with replacement text and description."""

    insert: str
    meta: str = ""


def _extract_mention_fragment(text: str) -> str | None:
    """Return the active ``@file`` query fragment at the end of ``text``, or None."""
    index = text.rfind("@")
    if index == -1:
        return None
    if index > 0:
        prev = text[index - 1]
        if prev.isalnum() or prev in _TRIGGER_GUARDS:
            return None
    fragment = text[index + 1 :]
    if any(ch.isspace() for ch in fragment):
        return None
    return fragment


class SlashCompleter:
    """Completes slash commands when the input line starts with ``/``."""

    def __init__(self, registry: SlashRegistry | None = None) -> None:
        self._registry = registry or default_slash_registry()

    def suggestions(self, text_before_cursor: str) -> list[Suggestion]:
        """Return matching slash command suggestions ranked prefix-first, then substring."""
        if not text_before_cursor.startswith("/") or any(
            char.isspace() for char in text_before_cursor
        ):
            return []

        prefix = text_before_cursor[1:].casefold()
        prefix_hits: list[Suggestion] = []
        contains_hits: list[Suggestion] = []
        for command in self._registry.commands():
            name = command.name.casefold()
            suggestion = Suggestion(
                insert=f"/{command.name}",
                meta=command.description,
            )
            if name.startswith(prefix):
                prefix_hits.append(suggestion)
            elif prefix in name:
                contains_hits.append(suggestion)
        return prefix_hits + contains_hits


class FileMentionCompleter:
    """Completes project file paths after an ``@`` mention using subsequence fuzzy ranking."""

    def __init__(self, cwd: Path, policy: SkipPolicy | None = None) -> None:
        self._cwd = cwd
        self._policy = policy
        self._cache_at: float = -_FILE_SCAN_TTL
        self._files: list[str] = []
        self._top_cache_at: float = -_FILE_SCAN_TTL
        self._top_files: list[str] = []

    def _get_skip_policy(self) -> SkipPolicy:
        """Return the configured SkipPolicy, lazily loading ``.gitignore`` on first scan."""
        if self._policy is None:
            self._policy = SkipPolicy.default(gitignore=load_gitignore(self._cwd))
        return self._policy

    def _scan_top_level(self) -> list[str]:
        """Return immediate children of ``cwd`` (TTL-cached for short queries)."""
        now = time.monotonic()
        if now - self._top_cache_at < _FILE_SCAN_TTL:
            return self._top_files
        self._top_cache_at = now

        policy = self._get_skip_policy()
        entries: list[str] = []
        try:
            for entry in sorted(self._cwd.iterdir(), key=lambda p: p.name):
                if should_skip(Path(entry.name), policy):
                    continue
                entries.append(entry.name + ("/" if entry.is_dir() else ""))
                if len(entries) >= _MAX_MENTION_FILES:
                    break
        except OSError:
            return self._top_files
        self._top_files = entries
        return self._top_files

    def _scan_tree(self) -> list[str]:
        """Walk ``cwd`` recursively honoring SkipPolicy and return relative paths (directories first)."""
        now = time.monotonic()
        if now - self._cache_at < _FILE_SCAN_TTL:
            return self._files
        self._cache_at = now

        policy = self._get_skip_policy()
        found: list[str] = []
        stack: list[Path] = [self._cwd]
        while stack and len(found) < _MAX_MENTION_FILES:
            directory = stack.pop()
            try:
                with os.scandir(directory) as entries:
                    listing = list(entries)
            except OSError:
                continue
            for entry in listing:
                rel = (
                    Path(entry.name)
                    if directory == self._cwd
                    else directory.relative_to(self._cwd) / entry.name
                )
                if should_skip(rel, policy):
                    continue
                if entry.is_dir(follow_symlinks=False):
                    found.append(rel.as_posix() + "/")
                    stack.append(Path(entry.path))
                else:
                    found.append(rel.as_posix())
                if len(found) >= _MAX_MENTION_FILES:
                    break

        self._files = sorted(found, key=lambda p: (not p.endswith("/"), p.casefold()))
        return self._files

    def _candidate_paths(self, fragment: str) -> list[str]:
        """Select top-level entries for short queries without ``/``, or the full tree otherwise."""
        if "/" not in fragment and len(fragment) < _TOP_LEVEL_MAX_QUERY:
            return self._scan_top_level()
        return self._scan_tree()

    @staticmethod
    def _rank_subsequence(fragment: str, path: str) -> tuple[int, int, int] | None:
        """Rank ``path`` against ``fragment`` as ``(tier, first_index, depth)``, or None if no match."""
        frag = fragment.casefold()
        lower = path.casefold()
        base = path.rstrip("/").rsplit("/", 1)[-1].casefold()
        depth = path.count("/")

        if base.startswith(frag):
            return (0, 0, depth)
        if frag in base:
            return (1, base.index(frag), depth)

        pos = lower.find(frag[0])
        if pos == -1:
            return None
        idx = 0
        for char in lower:
            if char == frag[idx]:
                idx += 1
                if idx == len(frag):
                    return (2, pos, depth)
        return None

    def suggestions(self, text_before_cursor: str) -> list[Suggestion]:
        """Return ranked file/directory suggestions for the active ``@`` mention."""
        fragment = _extract_mention_fragment(text_before_cursor)
        if fragment is None:
            return []
        candidate = fragment.rstrip("/")
        if candidate and (self._cwd / candidate).is_file():
            return []

        ranked: list[tuple[tuple[int, int, int], str]] = []
        for path in self._candidate_paths(fragment):
            ranks = self._rank_subsequence(fragment, path)
            if ranks is not None:
                ranked.append((ranks, path))
        ranked.sort(key=lambda item: item[0])

        return [Suggestion(insert=path, meta=path) for _, path in ranked[:_MAX_MENTION_RESULTS]]


class CompletionSource:
    """Combines slash command, ``/resume``, and ``@file`` mention completers for a line of input."""

    def __init__(self, registry: SlashRegistry | None = None, cwd: Path | None = None) -> None:
        self._cwd = cwd
        self._slash = SlashCompleter(registry)
        self._mention = FileMentionCompleter(cwd) if cwd is not None else None
        self._sessions: list[SessionSummary] | None = None
        self._sessions_at = float("-inf")

    def invalidate_sessions(self) -> None:
        """Drop the cached session list after a session switch or creation."""
        self._sessions = None
        self._sessions_at = float("-inf")

    def _session_summaries(self) -> list[SessionSummary]:
        """Return cached session summaries, refreshing after the short TTL."""
        now = time.monotonic()
        if self._sessions is None or now - self._sessions_at >= _SESSION_LIST_TTL:
            assert self._cwd is not None
            self._sessions = list_sessions(self._cwd)
            self._sessions_at = time.monotonic()
        return self._sessions

    def _resume_suggestions(self, prefix: str) -> list[Suggestion]:
        """Return session ID completion suggestions for ``/resume <prefix>``."""
        if self._cwd is None:
            return []
        needle = prefix.casefold()
        hits: list[Suggestion] = []
        for summary in self._session_summaries():
            if summary.session_id.casefold().startswith(needle):
                hits.append(
                    Suggestion(
                        insert=f"/resume {summary.session_id}",
                        meta=format_session_label(summary),
                    )
                )
        return hits

    def requires_thread(self, line: str) -> bool:
        """Return True when resolving ``line`` may perform filesystem/session I/O."""
        if line.startswith("/") and not any(ch.isspace() for ch in line):
            return False
        if line.startswith("/resume "):
            arg = line[len("/resume ") :]
            if not any(ch.isspace() for ch in arg):
                return True
        return self._mention is not None and _extract_mention_fragment(line) is not None

    def suggestions(self, line: str) -> tuple[list[Suggestion], int]:
        """Return ``(suggestions, replace_len)`` for the active word at the end of ``line``."""
        if line.startswith("/") and not any(ch.isspace() for ch in line):
            return self._slash.suggestions(line), len(line)
        if line.startswith("/resume "):
            arg = line[len("/resume ") :]
            if not any(ch.isspace() for ch in arg):
                resume_hits = self._resume_suggestions(arg)
                if resume_hits:
                    return resume_hits, len(line)
        if self._mention is not None:
            mentions = self._mention.suggestions(line)
            if mentions:
                index = line.rfind("@")
                return mentions, len(line) - index
        return [], 0

    async def suggestions_async(self, line: str) -> tuple[list[Suggestion], int]:
        """Resolve suggestions without blocking the UI loop for filesystem/session I/O."""
        if not self.requires_thread(line):
            return self.suggestions(line)
        return await asyncio.to_thread(self.suggestions, line)
