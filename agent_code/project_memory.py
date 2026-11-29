"""Loader for project-level ``AGENT.md`` instructions."""

from __future__ import annotations

from pathlib import Path

_MAX_AGENT_MD_BYTES = 50 * 1024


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
