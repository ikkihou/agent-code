"""System prompt assembly from core guidance, project rules, and memory index."""

from __future__ import annotations

from pathlib import Path

from .memory import load_agent_md, load_index
from .subagent_defs import load_subagent_definitions, render_subagent_catalog

_SYSTEM_CORE = (
    "You are an AI coding agent running inside a CLI harness. "
    "You have access to tools for reading/writing files, running shell commands, "
    "searching the web, asking the user questions, and delegating focused work to "
    "isolated subagents. "
    "Use tools when needed; respond directly when you can."
)


def build_system_prompt(cwd: Path, *, include_subagents: bool = True) -> str:
    """Assemble the system prompt from core guidance, ``AGENT.md``, and ``MEMORY.md``."""
    parts: list[str] = [_SYSTEM_CORE]
    agent_md = load_agent_md(cwd)
    if agent_md:
        parts.append(agent_md)

    memory_idx = load_index(cwd)
    if memory_idx:
        parts.append(f"<project-memory>\n{memory_idx}\n</project-memory>")

    if include_subagents:
        catalog = render_subagent_catalog(load_subagent_definitions(cwd))
        if catalog:
            parts.append(catalog)

    return "\n\n".join(parts)
