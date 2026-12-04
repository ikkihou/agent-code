"""Project rules (``AGENT.md``) loader and cross-session memory store (``.agent/memory/``)."""

from __future__ import annotations

import hashlib
import re
import threading
from dataclasses import dataclass
from pathlib import Path

MEMORY_TYPES: tuple[str, ...] = ("user", "feedback", "project", "reference")
MEMORY_DIR = ".agent/memory"
INDEX_FILE = "MEMORY.md"
INDEX_MAX_LINES = 200
INDEX_MAX_BYTES = 25 * 1024
_MAX_AGENT_MD_BYTES = 50 * 1024
_MEMDIR_LOCK = threading.RLock()


@dataclass
class MemoryEntry:
    """Single cross-session memory record."""

    mem_type: str
    title: str
    slug: str
    body: str
    file_path: str


def load_agent_md(cwd: Path) -> str | None:
    """Read ``<cwd>/AGENT.md`` wrapped in ``<project-rules>``, truncated at 50 KiB."""
    agent_md = cwd / "AGENT.md"
    if not agent_md.exists():
        return None

    content = agent_md.read_text(encoding="utf-8", errors="replace").strip()
    if not content:
        return None

    raw_bytes = content.encode("utf-8")
    if len(raw_bytes) > _MAX_AGENT_MD_BYTES:
        truncated = raw_bytes[:_MAX_AGENT_MD_BYTES].decode("utf-8", errors="replace")
        content = truncated + "\n\n[... AGENT.md truncated at 50 KB ...]"

    return f"<project-rules>\n{content}\n</project-rules>"


def make_slug(title: str, max_len: int = 64) -> str:
    """Convert ``title`` into a filename-safe ASCII slug (falling back to a SHA-1 prefix)."""
    slug = title.lower().strip()
    slug = re.sub(r"[^a-z0-9\s-]", "", slug)
    slug = re.sub(r"[-\s]+", "-", slug)
    slug = slug.strip("-")[:max_len]
    if not slug:
        slug = "mem-" + hashlib.sha1(title.encode("utf-8")).hexdigest()[:8]
    return slug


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
