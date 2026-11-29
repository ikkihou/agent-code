"""Path helpers and size constants for ``.agent/memory/``."""

from __future__ import annotations

from pathlib import Path

from .types import MEMORY_TYPES

MEMORY_DIR = ".agent/memory"
INDEX_FILE = "MEMORY.md"
INDEX_MAX_LINES = 200
INDEX_MAX_BYTES = 25 * 1024


def get_memdir(cwd: Path) -> Path:
    """Return the root memory directory path under ``cwd``."""
    return cwd / MEMORY_DIR


def ensure_memdir(cwd: Path) -> Path:
    """Create the root memory directory and all category subdirectories if missing."""
    memdir = get_memdir(cwd)
    memdir.mkdir(parents=True, exist_ok=True)
    for sub in MEMORY_TYPES:
        (memdir / sub).mkdir(exist_ok=True)
    return memdir


def index_path(cwd: Path) -> Path:
    """Return the path to ``MEMORY.md`` under ``cwd``."""
    return get_memdir(cwd) / INDEX_FILE


def topic_path(cwd: Path, mem_type: str, slug: str) -> Path:
    """Return the markdown file path for a memory topic."""
    return get_memdir(cwd) / mem_type / f"{slug}.md"
