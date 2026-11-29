"""Data types and slug normalization for cross-session memory entries."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass

MEMORY_TYPES: tuple[str, ...] = ("user", "feedback", "project", "reference")


@dataclass
class MemoryEntry:
    """Single cross-session memory record."""

    mem_type: str
    title: str
    slug: str
    body: str
    file_path: str


def make_slug(title: str, max_len: int = 64) -> str:
    """Convert ``title`` into a filename-safe ASCII slug (falling back to a SHA-1 prefix)."""
    slug = title.lower().strip()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"[-\s]+", "-", slug)
    slug = slug.strip("-")[:max_len]
    if not slug:
        slug = "mem-" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    return slug
