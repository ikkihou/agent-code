"""Placeholder caching for oversized bracketed pastes in the REPL input."""

from __future__ import annotations

import re

PASTE_PLACEHOLDER_LINES = 10
_MAX_PASTE_CHARS = 200_000
PASTE_TOKEN_RE = re.compile(r"\[Pasted text #\d+ \+\d+ lines\]")


def normalize_newlines(text: str) -> str:
    """Normalize CRLF and lone CR line endings to LF (Windows console pastes use CR)."""
    return text.replace("\r\n", "\n").replace("\r", "\n")


def is_oversized_paste(text: str) -> bool:
    """Return True when ``text`` exceeds ``PASTE_PLACEHOLDER_LINES`` lines."""
    return normalize_newlines(text).count("\n") + 1 > PASTE_PLACEHOLDER_LINES


class PasteCache:
    """Stores oversized pastes under compact ``[Pasted text #N +K lines]`` tokens."""

    def __init__(self) -> None:
        self._entries: dict[int, tuple[str, str]] = {}
        self._next_id = 1

    def register(self, text: str) -> str:
        """Cache ``text`` (capped at ``_MAX_PASTE_CHARS``) and return its placeholder token."""
        content = normalize_newlines(text)
        if len(content) > _MAX_PASTE_CHARS:
            dropped = len(content) - _MAX_PASTE_CHARS
            content = content[:_MAX_PASTE_CHARS] + f"\n[... truncated, {dropped} chars dropped]"
        entry_id = self._next_id
        self._next_id += 1
        lines = content.count("\n") + (1 if content and not content.endswith("\n") else 0)
        token = f"[Pasted text #{entry_id} +{lines} lines]"
        self._entries[entry_id] = (token, content)
        return token

    def expand(self, text: str) -> str:
        """Replace all registered placeholder tokens in ``text`` with their stored content."""
        result = text
        for token, content in self._entries.values():
            if token in result:
                result = result.replace(token, content)
        return result
