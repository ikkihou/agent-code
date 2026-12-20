"""Context budgeting and pairing-safe conversation compaction."""

from __future__ import annotations

from .budget import (
    DEFAULT_COMPACT_THRESHOLD,
    DEFAULT_RESERVE_TOKENS,
    DEFAULT_TARGET_RATIO,
    FALLBACK_WINDOW,
    PROVIDER_WINDOWS,
    BudgetSnapshot,
    ContextBudget,
    ratio_bar,
    resolve_window,
)
from .compaction import compact_to_budget, is_safe_boundary

__all__ = [
    "BudgetSnapshot",
    "ContextBudget",
    "DEFAULT_COMPACT_THRESHOLD",
    "DEFAULT_RESERVE_TOKENS",
    "DEFAULT_TARGET_RATIO",
    "FALLBACK_WINDOW",
    "PROVIDER_WINDOWS",
    "compact_to_budget",
    "is_safe_boundary",
    "ratio_bar",
    "resolve_window",
]
