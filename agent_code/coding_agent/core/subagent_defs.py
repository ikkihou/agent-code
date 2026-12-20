"""Subagent definitions: built-ins, markdown frontmatter loader, and catalog rendering."""

from __future__ import annotations

import re
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# Hard ceiling for a custom agent's ``max_steps`` frontmatter so a misconfigured
# or malicious definition cannot run an unbounded number of provider steps.
MAX_CUSTOM_SUBAGENT_STEPS = 100


@dataclass(frozen=True)
class SubagentDefinition:
    """Declarative configuration for one subagent type."""

    name: str
    description: str
    system_prompt: str
    tools: tuple[str, ...] | None = None
    max_steps: int | None = None
    source: str = "builtin"


@dataclass(frozen=True)
class SubagentRequest:
    """Tool-level request to run one isolated subagent task."""

    description: str
    prompt: str
    subagent_type: str = "general-purpose"


@dataclass
class SubagentResult:
    """Outcome returned by a ``SubagentRunner`` to the parent tool call."""

    content: str
    is_error: bool = False
    agent_type: str = ""
    steps: int = 0
    tool_calls: int = 0


SubagentRunner = Callable[..., Awaitable[SubagentResult]]

BUILTIN_SUBAGENTS: tuple[SubagentDefinition, ...] = (
    SubagentDefinition(
        name="general-purpose",
        description=(
            "General-purpose agent for researching complex questions, searching code, "
            "and executing multi-step tasks."
        ),
        system_prompt=(
            "You are a general-purpose subagent. Investigate the assigned task thoroughly, "
            "use the available tools as needed, and return a clear final report with the "
            "findings or completed work. Do not launch further subagents."
        ),
        tools=None,
        source="builtin",
    ),
    SubagentDefinition(
        name="explore",
        description=(
            "Read-only search agent for locating files, symbols, and answering questions "
            "about the codebase."
        ),
        system_prompt=(
            "You are a read-only exploration subagent. Search the codebase efficiently, "
            "never modify files, and report concrete findings with file paths and line "
            "numbers where possible. Do not launch further subagents."
        ),
        tools=("read_file", "list_files", "glob", "grep", "memory_recall"),
        source="builtin",
    ),
    SubagentDefinition(
        name="plan",
        description=(
            "Read-only planning agent for inspecting the codebase and producing an "
            "implementation plan."
        ),
        system_prompt=(
            "You are a planning subagent. Inspect the codebase using read-only tools and "
            "return a concrete, ordered implementation plan with relevant files, risks, "
            "and verification steps. Do not modify files and do not launch further subagents."
        ),
        tools=("read_file", "list_files", "glob", "grep", "memory_recall", "todo_write"),
        source="builtin",
    ),
)

_NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]*$")

_CUSTOM_AGENT_DIRS: tuple[str, ...] = (".claude/agents", ".agent/agents")


def _parse_frontmatter(text: str) -> tuple[dict[str, list[str]], str]:
    """Parse simple ``---`` frontmatter into key -> raw value lines and return the body."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text.strip()
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return {}, text.strip()

    meta: dict[str, list[str]] = {}
    current: str | None = None
    for raw in lines[1:end]:
        line = raw.strip()
        if not line:
            continue
        if line.startswith("- ") and current is not None:
            meta[current].append(line[2:].strip().strip("\"'"))
            continue
        if ":" not in line:
            continue
        key, value = line.split(":", 1)
        key = key.strip().lower()
        value = value.strip()
        current = key
        meta[key] = [value] if value else []
    body = "\n".join(lines[end + 1 :]).strip()
    return meta, body


def _first_meta(meta: Mapping[str, list[str]], key: str) -> str:
    """Return the first non-empty raw value for ``key`` or an empty string."""
    for value in meta.get(key, []):
        if value.strip():
            return value.strip()
    return ""


def _parse_tools(meta: Mapping[str, list[str]]) -> tuple[str, ...] | None:
    """Parse ``tools`` frontmatter into a deduplicated tuple of tool names."""
    if "tools" not in meta:
        return None
    names: list[str] = []
    for raw in meta["tools"]:
        value = raw.strip()
        if value.startswith("[") and value.endswith("]"):
            value = value[1:-1]
        for part in re.split(r"[,\s]+", value):
            name = part.strip().strip("\"'")
            if name and name not in names:
                names.append(name)
    return tuple(names) if names else None


def _parse_int_meta(meta: Mapping[str, list[str]], key: str, *, maximum: int | None = None) -> int | None:
    """Parse a positive integer frontmatter value, returning None when absent/invalid.

    When ``maximum`` is provided, values above it are clamped rather than rejected so a
    permissive-but-bounded definition stays usable.
    """
    raw = _first_meta(meta, key)
    if not raw:
        return None
    try:
        value = int(raw)
    except ValueError:
        return None
    if value <= 0:
        return None
    return min(value, maximum) if maximum is not None else value


def parse_subagent_file(path: Path) -> SubagentDefinition | None:
    """Parse one markdown subagent definition; return None for unreadable or invalid files."""
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    meta, body = _parse_frontmatter(text)
    name = _first_meta(meta, "name") or path.stem
    if not _NAME_RE.match(name):
        return None
    description = _first_meta(meta, "description")
    if not description:
        first_line = next((line.strip() for line in body.splitlines() if line.strip()), "")
        description = first_line[:120] or name
    system_prompt = body or description
    return SubagentDefinition(
        name=name,
        description=description,
        system_prompt=system_prompt,
        tools=_parse_tools(meta),
        max_steps=_parse_int_meta(meta, "max_steps", maximum=MAX_CUSTOM_SUBAGENT_STEPS),
        source=str(path),
    )


def load_subagent_definitions(cwd: Path) -> dict[str, SubagentDefinition]:
    """Return built-in subagents plus custom markdown definitions under ``cwd``.

    Custom files live in ``.agent/agents/*.md`` (preferred) or ``.claude/agents/*.md``;
    later directories and files override earlier definitions with the same name.
    """
    definitions: dict[str, SubagentDefinition] = {d.name: d for d in BUILTIN_SUBAGENTS}
    for relative in _CUSTOM_AGENT_DIRS:
        directory = cwd / relative
        if not directory.is_dir():
            continue
        for path in sorted(directory.glob("*.md")):
            definition = parse_subagent_file(path)
            if definition is not None:
                definitions[definition.name] = definition
    return definitions


def render_subagent_catalog(definitions: Mapping[str, SubagentDefinition] | None = None) -> str:
    """Render the list of available subagent types for system-prompt injection."""
    if definitions is None:
        definitions = {d.name: d for d in BUILTIN_SUBAGENTS}
    if not definitions:
        return ""
    lines = [
        "<available-subagents>",
        (
            "Use the subagent tool to delegate focused work to an isolated subagent with "
            "its own context. Available subagent_type values:"
        ),
    ]
    for definition in definitions.values():
        tools = describe_subagent_tools(definition)
        lines.append(f"- {definition.name}: {definition.description} (tools: {tools})")
    lines.append("</available-subagents>")
    return "\n".join(lines)


def describe_subagent_tools(definition: SubagentDefinition) -> str:
    """Format the effective tool policy of ``definition`` for `/agents` output."""
    if definition.tools is None:
        return "all tools except subagent"
    return ", ".join(definition.tools) or "(none)"


def format_subagent_catalog(cwd: Path) -> str:
    """Return a human-readable list of built-in and custom subagents for ``/agents``."""
    definitions = load_subagent_definitions(cwd)
    lines = ["Available subagents:"]
    for definition in definitions.values():
        origin = "built-in" if definition.source == "builtin" else "custom"
        lines.append(f"  {definition.name} [{origin}] — {definition.description}")
        lines.append(f"    tools: {describe_subagent_tools(definition)}")
    return "\n".join(lines)


def unknown_subagent_message(
    requested: str,
    definitions: Mapping[str, SubagentDefinition],
) -> str:
    """Build an error message listing the valid subagent types."""
    available = ", ".join(sorted(definitions))
    return f"error: unknown subagent_type '{requested}'. Available types: {available}"


__all__ = [
    "BUILTIN_SUBAGENTS",
    "MAX_CUSTOM_SUBAGENT_STEPS",
    "SubagentDefinition",
    "SubagentRequest",
    "SubagentResult",
    "SubagentRunner",
    "describe_subagent_tools",
    "format_subagent_catalog",
    "load_subagent_definitions",
    "parse_subagent_file",
    "render_subagent_catalog",
    "unknown_subagent_message",
]
