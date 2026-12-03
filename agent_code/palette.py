"""Backwards-compatible access to the shared palette.

The definition now lives in :mod:`agent_code.theme`, together with the semantic style
role table. Prefer importing from ``agent_code.theme`` in new code.
"""

from __future__ import annotations

from .theme import PALETTE, Palette

__all__ = ["PALETTE", "Palette"]
