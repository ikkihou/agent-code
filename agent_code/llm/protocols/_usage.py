"""Defensive numeric coercion for provider-supplied usage and event payloads."""

from __future__ import annotations

from typing import Any


def safe_int(value: Any, default: int = 0) -> int:
    """Coerce a provider-supplied field to ``int``, returning ``default`` on bad data."""
    try:
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default
