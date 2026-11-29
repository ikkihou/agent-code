"""Token usage tracking, context window resolution, and compaction budget math."""

from __future__ import annotations

import json
import os
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

DEFAULT_COMPACT_THRESHOLD = 0.80
DEFAULT_TARGET_RATIO = 0.55
DEFAULT_RESERVE_TOKENS = 4096

PROVIDER_WINDOWS: dict[str, int] = {
    "anthropic": 131072,
    "deepseek": 131072,
    "mock": 8192,
}
FALLBACK_WINDOW = 131072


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


class ContextBudget:
    """Tracks estimated context token usage against the model window."""

    def __init__(
        self,
        window_tokens: int,
        compact_threshold: float = DEFAULT_COMPACT_THRESHOLD,
        target_ratio: float = DEFAULT_TARGET_RATIO,
        reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
    ) -> None:
        self.window_tokens = max(1, int(window_tokens))
        self.compact_threshold = compact_threshold
        self.target_ratio = target_ratio
        self.reserve_tokens = max(0, int(reserve_tokens))
        self.estimated_tokens = 0
        self.compactions = 0
        self.last_before_ratio = 0.0
        self.last_after_ratio = 0.0
        self.last_summarized_messages = 0

    def observe(self, usage: TokenUsage | None) -> None:
        """Replace the token estimate with an authoritative API usage report."""
        if usage is None:
            return
        self.estimated_tokens = max(0, usage.effective_context + usage.output_tokens)

    def reset(self, tokens: int) -> None:
        """Initialize the token estimate from the current message list."""
        self.estimated_tokens = max(0, int(tokens))

    def add_estimate(self, tokens: int) -> None:
        """Add estimated tokens for messages appended after the last usage report."""
        self.estimated_tokens = max(0, self.estimated_tokens + int(tokens))

    @property
    def usage_ratio(self) -> float:
        """Current token estimate as a fraction of the context window."""
        return self.estimated_tokens / self.window_tokens

    def should_compact(self) -> bool:
        """Return True when estimated tokens plus response reserve reach the threshold."""
        return self.estimated_tokens + self.reserve_tokens >= (
            self.compact_threshold * self.window_tokens
        )

    def target_tokens(self) -> int:
        """Target token count after compaction."""
        return max(1, int(self.target_ratio * self.window_tokens))

    def record_compaction(
        self,
        before_ratio: float,
        after_ratio: float,
        summarized_messages: int,
    ) -> None:
        """Record compaction statistics and update the current token estimate."""
        self.compactions += 1
        self.last_before_ratio = before_ratio
        self.last_after_ratio = after_ratio
        self.last_summarized_messages = summarized_messages
        self.estimated_tokens = max(1, int(after_ratio * self.window_tokens))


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


def resolve_window(
    provider: str,
    env: Mapping[str, str] | None = None,
    override: int = 0,
) -> int:
    """Resolve context window size: CLI override > CONTEXT_WINDOW_TOKENS env > provider default."""
    if override > 0:
        return override

    environment = os.environ if env is None else env
    raw = environment.get("CONTEXT_WINDOW_TOKENS")
    if raw:
        try:
            parsed = int(raw)
        except ValueError:
            parsed = 0
        if parsed > 0:
            return parsed

    return PROVIDER_WINDOWS.get(provider, FALLBACK_WINDOW)


def ratio_bar(ratio: float, width: int = 20) -> str:
    """Format a 0..1 usage ratio as an ASCII progress bar with percentage."""
    clamped = min(max(ratio, 0.0), 1.0)
    filled = int(round(clamped * width))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {clamped:.0%}"
