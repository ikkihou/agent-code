"""Context window resolution, usage ratio tracking, and compaction budget math."""

from __future__ import annotations

import os
import threading
from collections.abc import Mapping
from dataclasses import dataclass

from agent_code.llm import TokenUsage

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
class BudgetSnapshot:
    """Thread-safe point-in-time snapshot of ContextBudget state."""

    window_tokens: int
    compact_threshold: float
    estimated_tokens: int
    usage_ratio: float
    should_compact: bool
    compactions: int
    last_before_ratio: float
    last_after_ratio: float
    last_summarized_messages: int


class ContextBudget:
    """Tracks estimated context token usage against the model window."""

    def __init__(
        self,
        window_tokens: int,
        compact_threshold: float = DEFAULT_COMPACT_THRESHOLD,
        target_ratio: float = DEFAULT_TARGET_RATIO,
        reserve_tokens: int = DEFAULT_RESERVE_TOKENS,
    ) -> None:
        self._lock = threading.RLock()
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
        with self._lock:
            self.estimated_tokens = max(0, usage.effective_context + usage.output_tokens)

    def reset(self, tokens: int) -> None:
        """Initialize the token estimate from the current message list."""
        with self._lock:
            self.estimated_tokens = max(0, int(tokens))

    def reset_all(self, tokens: int = 0) -> None:
        """Atomically reset compaction counters and set ``estimated_tokens``."""
        with self._lock:
            self.compactions = 0
            self.last_before_ratio = 0.0
            self.last_after_ratio = 0.0
            self.last_summarized_messages = 0
            self.estimated_tokens = max(0, int(tokens))

    def add_estimate(self, tokens: int) -> None:
        """Add estimated tokens for messages appended after the last usage report."""
        with self._lock:
            self.estimated_tokens = max(0, self.estimated_tokens + int(tokens))

    @property
    def usage_ratio(self) -> float:
        """Current token estimate as a fraction of the context window."""
        with self._lock:
            return self.estimated_tokens / self.window_tokens

    def should_compact(self) -> bool:
        """Return True when estimated tokens plus response reserve reach the threshold."""
        with self._lock:
            return self.estimated_tokens + self.reserve_tokens >= (
                self.compact_threshold * self.window_tokens
            )

    def target_tokens(self) -> int:
        """Target token count after compaction."""
        with self._lock:
            return max(1, int(self.target_ratio * self.window_tokens))

    def record_compaction(
        self,
        before_ratio: float,
        after_ratio: float,
        summarized_messages: int,
    ) -> None:
        """Record compaction statistics and update the current token estimate."""
        with self._lock:
            self.compactions += 1
            self.last_before_ratio = before_ratio
            self.last_after_ratio = after_ratio
            self.last_summarized_messages = summarized_messages
            self.estimated_tokens = max(1, int(after_ratio * self.window_tokens))

    def snapshot(self) -> BudgetSnapshot:
        """Return a consistent point-in-time snapshot of all budget fields."""
        with self._lock:
            return BudgetSnapshot(
                window_tokens=self.window_tokens,
                compact_threshold=self.compact_threshold,
                estimated_tokens=self.estimated_tokens,
                usage_ratio=self.estimated_tokens / self.window_tokens,
                should_compact=self.should_compact(),
                compactions=self.compactions,
                last_before_ratio=self.last_before_ratio,
                last_after_ratio=self.last_after_ratio,
                last_summarized_messages=self.last_summarized_messages,
            )


def resolve_window(
    provider: str,
    env: Mapping[str, str] | None = None,
    override: int = 0,
) -> int:
    """Resolve context window size: CLI override > env > provider config > static table."""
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

    # The provider's settings.json entry carries its window size when declared.
    try:
        from agent_code.llm import get_provider
    except ImportError:  # pragma: no cover - circular-import guard in odd init orders
        return PROVIDER_WINDOWS.get(provider, FALLBACK_WINDOW)

    config = get_provider(provider)
    if config is not None and config.context_window and config.context_window > 0:
        return config.context_window

    return PROVIDER_WINDOWS.get(provider, FALLBACK_WINDOW)


def ratio_bar(ratio: float, width: int = 20) -> str:
    """Format a 0..1 usage ratio as an ASCII progress bar with percentage."""
    clamped = min(max(ratio, 0.0), 1.0)
    filled = int(round(clamped * width))
    return "[" + "#" * filled + "-" * (width - filled) + f"] {clamped:.0%}"
