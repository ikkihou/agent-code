"""Prompt submission history and draft-preserving recall cursor."""

from __future__ import annotations


class PromptHistory:
    """Stores submitted prompts and recalls them while preserving the unsubmitted draft."""

    def __init__(self) -> None:
        self._entries: list[str] = []
        self._index: int | None = None
        self._draft = ""

    @property
    def entries(self) -> tuple[str, ...]:
        """Return the recorded history entries oldest-first."""
        return tuple(self._entries)

    def record(self, text: str) -> None:
        """Append a non-empty submitted prompt and reset the recall cursor."""
        cleaned = text.strip()
        if cleaned and (not self._entries or self._entries[-1] != cleaned):
            self._entries.append(cleaned)
        self._index = None
        self._draft = ""

    def previous(self, current_text: str) -> str | None:
        """Recall the previous entry, saving ``current_text`` as the draft first."""
        if not self._entries:
            return None
        if self._index is None:
            self._draft = current_text
            self._index = len(self._entries) - 1
        elif self._index > 0:
            self._index -= 1
        return self._entries[self._index]

    def next(self) -> str | None:
        """Recall the next entry, or restore the saved draft after the newest entry."""
        if self._index is None:
            return None
        if self._index < len(self._entries) - 1:
            self._index += 1
            return self._entries[self._index]
        self._index = None
        return self._draft
