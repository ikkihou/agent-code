"""Read, write, and keyword-recall operations for cross-session memories."""

from __future__ import annotations

import threading
from pathlib import Path

from .paths import (
    INDEX_MAX_BYTES,
    INDEX_MAX_LINES,
    ensure_memdir,
    get_memdir,
    index_path,
    topic_path,
)
from .types import MEMORY_TYPES, MemoryEntry, make_slug

_MEMDIR_LOCK = threading.RLock()


def load_index(cwd: Path) -> str | None:
    """Read ``MEMORY.md``, truncating to ``INDEX_MAX_LINES`` and ``INDEX_MAX_BYTES``."""
    with _MEMDIR_LOCK:
        ipath = index_path(cwd)
        if not ipath.exists():
            return None
        text = ipath.read_text(encoding="utf-8", errors="replace").strip()
        if not text:
            return None

        lines = text.splitlines()
        if len(lines) > INDEX_MAX_LINES:
            header = lines[:2] if lines[0].startswith("#") else []
            body = lines[2:] if header else lines
            lines = header + body[-(INDEX_MAX_LINES - len(header)) :]
            text = "\n".join(lines)

        text_bytes = text.encode("utf-8")
        if len(text_bytes) > INDEX_MAX_BYTES:
            truncated = text_bytes[:INDEX_MAX_BYTES].decode("utf-8", errors="replace")
            last_nl = truncated.rfind("\n")
            text = truncated[:last_nl] if last_nl > 0 else truncated
        return text


def _resolve_unique_topic_path(cwd: Path, mem_type: str, slug: str) -> Path:
    """Return an unused topic path, appending a numeric suffix on slug collision."""
    candidate = topic_path(cwd, mem_type, slug)
    counter = 1
    while candidate.exists():
        candidate = topic_path(cwd, mem_type, f"{slug}-{counter}")
        counter += 1
    return candidate


def _format_index_hook(body: str, max_chars: int = 60) -> str:
    """Extract a short single-line summary hook from ``body``."""
    cleaned = body.strip()
    hook = cleaned[:max_chars]
    if len(cleaned) > max_chars:
        cut = hook.rfind(" ")
        hook = (hook[:cut] if cut > 0 else hook) + "..."
    return hook


def _parse_frontmatter(text: str, default_title: str) -> tuple[str, str]:
    """Parse ``(title, body)`` from a markdown memory file with optional YAML frontmatter."""
    title = default_title
    body = text
    if text.startswith("---"):
        parts = text.split("---", 2)
        if len(parts) >= 3:
            for line in parts[1].splitlines():
                if line.startswith("title:"):
                    title = line.split(":", 1)[1].strip()
            body = parts[2].strip()
    return title, body


def write_memory(cwd: Path, mem_type: str, title: str, body: str) -> MemoryEntry:
    """Write a memory file under ``.agent/memory/<mem_type>/`` and append to ``MEMORY.md``."""
    if mem_type not in MEMORY_TYPES:
        raise ValueError(f"unknown memory type: {mem_type}, expected one of {MEMORY_TYPES}")

    with _MEMDIR_LOCK:
        ensure_memdir(cwd)
        tpath = _resolve_unique_topic_path(cwd, mem_type, make_slug(title))
        frontmatter = f"---\ntype: {mem_type}\ntitle: {title}\n---\n\n"
        tpath.write_text(frontmatter + body, encoding="utf-8")

        hook = _format_index_hook(body)
        ipath = index_path(cwd)
        index_line = f"- [{title}]({mem_type}/{tpath.name}) — {hook}\n"
        if not ipath.exists():
            ipath.write_text("# Memory Index\n\n" + index_line, encoding="utf-8")
        else:
            with open(ipath, "a", encoding="utf-8") as f:
                f.write(index_line)

        return MemoryEntry(
            mem_type=mem_type,
            title=title,
            slug=tpath.stem,
            body=body,
            file_path=str(tpath.relative_to(cwd)),
        )


def recall_memory(cwd: Path, query: str, top_k: int = 5) -> list[MemoryEntry]:
    """Search memory files by whitespace-delimited keywords, ranked by hit ratio and mtime."""
    with _MEMDIR_LOCK:
        memdir = get_memdir(cwd)
        if not memdir.is_dir():
            return []
        keywords = query.lower().split()
        if not keywords:
            return []

        scored: list[tuple[float, float, MemoryEntry]] = []
        for mtype in MEMORY_TYPES:
            type_dir = memdir / mtype
            if not type_dir.is_dir():
                continue
            for md_file in type_dir.glob("*.md"):
                text = md_file.read_text(encoding="utf-8", errors="replace")
                text_lower = text.lower()
                hits = sum(1 for kw in keywords if kw in text_lower)
                if hits == 0:
                    continue
                default_title = md_file.stem.replace("-", " ").title()
                title, body = _parse_frontmatter(text, default_title)
                scored.append(
                    (
                        hits / len(keywords),
                        md_file.stat().st_mtime,
                        MemoryEntry(
                            mem_type=mtype,
                            title=title,
                            slug=md_file.stem,
                            body=body,
                            file_path=str(md_file.relative_to(cwd)),
                        ),
                    )
                )

        scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        return [entry for _, _, entry in scored[:top_k]]
