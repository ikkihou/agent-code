"""Token accounting and heuristic context-size estimates for canonical messages."""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class TokenUsage:
    """Token counts reported by a completed model response."""

    input_tokens: int
    cache_read_tokens: int = 0
    output_tokens: int = 0

    @property
    def effective_context(self) -> int:
        """Context tokens carried into the next request (avoids double-counting cache reads)."""
        return self.input_tokens if self.input_tokens else self.cache_read_tokens


def estimate_tokens(text: str) -> int:
    """Estimate token count using a chars/4 heuristic (minimum 1)."""
    return max(1, len(text) // 4)


def estimate_message_tokens(message: Mapping[str, Any]) -> int:
    """Estimate token count for a single conversation message."""
    content = message.get("content")
    if isinstance(content, str):
        return estimate_tokens(content)
    if content is None:
        return 0
    try:
        serialized = json.dumps(content, ensure_ascii=False, default=str)
    except TypeError, ValueError:
        serialized = str(content)
    return estimate_tokens(serialized)


def estimate_messages_tokens(messages: Sequence[Mapping[str, Any]]) -> int:
    """Estimate total token count across a sequence of messages."""
    return sum(estimate_message_tokens(message) for message in messages)
