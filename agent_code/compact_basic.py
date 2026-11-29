"""Deterministic, pairing-safe conversation history compaction."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from .context import estimate_message_tokens, estimate_messages_tokens

_PIN_COUNT = 2


def compact_to_budget(
    messages: list[dict[str, Any]],
    target_tokens: int,
    keep_recent_tokens: int,
) -> list[dict[str, Any]] | None:
    """Replace the middle of ``messages`` with a ``<compacted-history>`` summary.

    Preserves the pinned prefix and recent messages without splitting ``tool_use`` /
    ``tool_result`` pairs. Returns ``None`` if no safe cut reduces token usage.
    """
    if len(messages) <= _PIN_COUNT + 1:
        return None

    start = _find_safe_start(messages, _PIN_COUNT)
    if start >= len(messages) - 1:
        return None

    pinned_tokens = estimate_messages_tokens(messages[:start])
    summary_reserve = min(512, max(64, target_tokens // 10))
    recent_budget = max(
        1,
        min(max(1, keep_recent_tokens), target_tokens - pinned_tokens - summary_reserve),
    )

    cut_hint = _find_recent_cut(messages, start, recent_budget)
    cut = _find_safe_cut_at_or_before(messages, cut_hint, start + 1)
    if cut is None:
        return None

    middle = messages[start:cut]
    if not middle:
        return None

    compacted = messages[:start] + [_build_summary_message(middle)] + messages[cut:]
    if estimate_messages_tokens(compacted) >= estimate_messages_tokens(messages):
        return None
    return compacted


def _content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract dict content blocks from a structured message."""
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


def _tool_use_ids(message: dict[str, Any]) -> set[str]:
    """Return all tool_use block IDs from an assistant message."""
    if message.get("role") != "assistant":
        return set()
    return {
        str(block["id"])
        for block in _content_blocks(message)
        if block.get("type") == "tool_use" and block.get("id")
    }


def _tool_result_ids(message: dict[str, Any]) -> set[str]:
    """Return all tool_use_id values answered by a user message."""
    if message.get("role") != "user":
        return set()
    return {
        str(block["tool_use_id"])
        for block in _content_blocks(message)
        if block.get("type") == "tool_result" and block.get("tool_use_id")
    }


def is_safe_boundary(messages: list[dict[str, Any]], index: int) -> bool:
    """Return True if splitting before ``messages[index]`` leaves no unanswered tool_use."""
    if index <= 0 or index >= len(messages):
        return True

    pending: set[str] = set()
    for message in messages[:index]:
        pending |= _tool_use_ids(message)
        pending -= _tool_result_ids(message)
    return not pending


def _find_safe_start(messages: list[dict[str, Any]], pin_count: int) -> int:
    """Advance the pinned prefix index past any open tool exchange."""
    start = pin_count
    while start < len(messages) and not is_safe_boundary(messages, start):
        start += 1
    return start


def _find_safe_cut_at_or_before(
    messages: list[dict[str, Any]],
    cut: int,
    min_cut: int,
) -> int | None:
    """Move ``cut`` backwards to the nearest safe boundary at or after ``min_cut``."""
    cut = min(cut, len(messages))
    while cut > min_cut and not is_safe_boundary(messages, cut):
        cut -= 1
    if cut < min_cut or not is_safe_boundary(messages, cut):
        return None
    return cut


def _find_recent_cut(
    messages: list[dict[str, Any]],
    start: int,
    keep_recent_tokens: int,
) -> int:
    """Return the earliest message index from the tail fitting within ``keep_recent_tokens``."""
    total = 0
    cut = len(messages)
    for index in range(len(messages) - 1, start - 1, -1):
        tokens = estimate_message_tokens(messages[index])
        if total + tokens > keep_recent_tokens and cut < len(messages):
            break
        total += tokens
        cut = index
    return max(cut, start + 1)


@dataclass
class _CompactionStats:
    """Aggregated tool and file statistics extracted from compacted messages."""

    message_count: int
    tool_count: int = 0
    tool_names: set[str] = field(default_factory=set)
    files_read: set[str] = field(default_factory=set)
    files_edited: set[str] = field(default_factory=set)
    commands: list[str] = field(default_factory=list)
    previous_summary: str | None = None


def _collect_compaction_stats(messages: list[dict[str, Any]]) -> _CompactionStats:
    """Scan messages being compacted and collect tool/file activity statistics."""
    stats = _CompactionStats(message_count=len(messages))
    for msg in messages:
        content = msg.get("content")
        if isinstance(content, str) and content.startswith("<compacted-history>"):
            stats.previous_summary = content
            continue
        for block in _content_blocks(msg):
            if block.get("type") != "tool_use":
                continue
            stats.tool_count += 1
            name = str(block.get("name", ""))
            if name:
                stats.tool_names.add(name)
            args = block.get("input", {}) or {}
            if name == "read_file" and args.get("path"):
                stats.files_read.add(str(args["path"]))
            elif name in ("file_write", "file_edit") and args.get("file_path"):
                stats.files_edited.add(str(args["file_path"]))
            elif name == "bash" and args.get("command"):
                cmd = str(args["command"])
                stats.commands.append(cmd[:80] + "..." if len(cmd) > 80 else cmd)
    return stats


def _format_summary_xml(stats: _CompactionStats, *, tokens_freed: int | None = None) -> str:
    """Render collected compaction statistics as a ``<compacted-history>`` XML block."""
    lines = ["<compacted-history>"]
    if stats.previous_summary:
        lines.append("  <previous-summary>")
        lines.extend(f"    {ln}" for ln in stats.previous_summary.splitlines())
        lines.append("  </previous-summary>")

    tools_used = ", ".join(sorted(stats.tool_names)) if stats.tool_names else "(none)"
    files_read = ", ".join(sorted(stats.files_read)) if stats.files_read else "(none)"
    files_edited = ", ".join(sorted(stats.files_edited)) if stats.files_edited else "(none)"
    commands_run = ", ".join(stats.commands[:20]) if stats.commands else "(none)"

    lines.extend(
        [
            f"  <message-count>{stats.message_count}</message-count>",
            f"  <tool-calls>{stats.tool_count}</tool-calls>",
            f"  <tools-used>{tools_used}</tools-used>",
            f"  <files-read>{files_read}</files-read>",
            f"  <files-edited>{files_edited}</files-edited>",
            f"  <commands-run>{commands_run}</commands-run>",
            "  <conclusions>(none)</conclusions>",
        ]
    )
    if tokens_freed is not None:
        lines.append(f"  <context-note>approximately {tokens_freed} tokens freed</context-note>")
    lines.append("</compacted-history>")
    return "\n".join(lines)


def _build_summary_message(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a synthetic user message summarizing compacted history and freed tokens."""
    stats = _collect_compaction_stats(messages)
    before_tokens = estimate_messages_tokens(messages)
    draft = {"role": "user", "content": _format_summary_xml(stats, tokens_freed=0)}
    freed = max(0, before_tokens - estimate_message_tokens(draft))
    return {"role": "user", "content": _format_summary_xml(stats, tokens_freed=freed)}
