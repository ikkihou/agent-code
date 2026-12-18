"""Protocol constraints and canonical-to-canonical history cleaning (TransformMessage).

``transform_messages`` is the last pass before a request goes out. It is driven by
the target protocol's declarative constraints rather than hardcoded vendor branches,
which is what makes cross-provider session continuation possible: any provider's
history can be cleaned into whatever the next provider accepts.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

from .types import (
    message_provenance,
    rename_tool_result_ids,
    rename_tool_use_ids,
    tool_result_ids,
    tool_result_message,
    tool_use_blocks,
    tool_use_ids,
)

ReplayThinking = Literal["never", "same_model", "always"]


@dataclass(frozen=True)
class ProtocolConstraints:
    """Declarative restrictions a wire protocol imposes on canonical history.

    Each protocol adapter module declares one instance; ``transform_messages``
    rewrites history to satisfy them. ``provider``/``model`` identify the target
    so the ``same_model`` thinking-replay policy can compare provenance.
    """

    provider: str = ""
    model: str = ""
    replay_thinking: ReplayThinking = "never"
    tool_call_id_pattern: str = r"^[a-zA-Z0-9_-]+$"
    max_tool_call_id_length: int = 64
    supports_images: bool = True
    supports_consecutive_user_messages: bool = True


_ANTHROPIC_CONSTRAINTS = ProtocolConstraints(
    provider="anthropic",
    replay_thinking="same_model",
)


def transform_messages(
    messages: Sequence[Mapping[str, Any]],
    constraints: ProtocolConstraints,
) -> list[dict[str, Any]]:
    """Clean canonical history into a form the target protocol accepts.

    Rules applied (order matters; ids are rewritten in one pass):

    1. Thinking blocks are dropped or kept per ``replay_thinking``.
    2. Tool-call ids that violate the protocol pattern are rewritten, with the
       matching ``tool_result`` blocks updated by the same mapping.
    3. Orphan ``tool_use`` blocks (no matching ``tool_result``) get synthetic
       error results appended so the request is never rejected upstream.
    4. Consecutive same-role messages are merged when the protocol forbids them.
    """
    cleaned = [_copy_message(message) for message in messages]
    _apply_thinking_policy(cleaned, constraints)
    id_mapping = _normalize_tool_call_ids(cleaned, constraints)
    _compensate_orphan_tool_uses(cleaned)
    if not constraints.supports_consecutive_user_messages:
        _merge_consecutive_user_messages(cleaned)
    _ = id_mapping
    return cleaned


def _copy_message(message: Mapping[str, Any]) -> dict[str, Any]:
    """Deep-enough copy: blocks are copied, provenance fields shared."""
    copied = dict(message)
    content = copied.get("content")
    if isinstance(content, list):
        copied["content"] = [
            dict(block) if isinstance(block, dict) else block for block in content
        ]
    return copied


def _apply_thinking_policy(
    messages: list[dict[str, Any]],
    constraints: ProtocolConstraints,
) -> None:
    """Drop thinking blocks the target protocol must not or cannot replay."""
    if constraints.replay_thinking == "always":
        return
    for message in messages:
        if message.get("role") != "assistant":
            continue
        if constraints.replay_thinking == "same_model":
            provider, model = message_provenance(message)
            if provider is None or model is None:
                _strip_thinking(message)
            elif provider != constraints.provider or model != constraints.model:
                _strip_thinking(message)
            continue
        _strip_thinking(message)


def _strip_thinking(message: dict[str, Any]) -> None:
    """Remove all thinking blocks from an assistant message in place."""
    content = message.get("content")
    if not isinstance(content, list):
        return
    message["content"] = [
        block for block in content if not (isinstance(block, dict) and block.get("type") == "thinking")
    ]


def _needs_rewrite(
    value: str,
    pattern: re.Pattern[str],
    constraints: ProtocolConstraints,
) -> bool:
    """Return True when ``value`` violates the protocol id pattern or length limit."""
    return (
        not value
        or not pattern.fullmatch(value)
        or len(value) > constraints.max_tool_call_id_length
    )


def _normalize_tool_call_ids(
    messages: list[dict[str, Any]],
    constraints: ProtocolConstraints,
) -> dict[str, str]:
    """Rewrite tool-call ids that violate the protocol pattern; returns the mapping."""
    pattern = re.compile(constraints.tool_call_id_pattern)
    mapping: dict[str, str] = {}
    taken: set[str] = set()
    for message in messages:
        for block in tool_use_blocks(message):
            old = str(block.get("id", ""))
            if old:
                taken.add(old)
        for old in tool_result_ids(message):
            if old:
                taken.add(old)

    for message in messages:
        for block in tool_use_blocks(message):
            old = str(block.get("id", ""))
            if not old or not _needs_rewrite(old, pattern, constraints):
                continue
            if old not in mapping:
                new_id = _make_compliant_id(old, constraints, mapping, taken)
                mapping[old] = new_id
                taken.add(new_id)
        for old in tool_result_ids(message):
            if old in mapping:
                continue
            if _needs_rewrite(old, pattern, constraints):
                new_id = _make_compliant_id(old, constraints, mapping, taken)
                mapping[old] = new_id
                taken.add(new_id)
    if not mapping:
        return {}
    for message in messages:
        rename_tool_use_ids(message, mapping)
        rename_tool_result_ids(message, mapping)
    return mapping


def _make_compliant_id(
    original: str,
    constraints: ProtocolConstraints,
    existing: dict[str, str],
    taken: set[str],
) -> str:
    """Derive a protocol-compliant, collision-free id from an arbitrary original id."""
    max_len = max(1, constraints.max_tool_call_id_length)
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", original).lstrip("_-")
    base = sanitized or "call"
    counter = len(existing)
    while True:
        suffix = f"_{counter:04d}"
        if len(suffix) >= max_len:
            candidate = suffix[-max_len:]
        else:
            candidate = base[: max_len - len(suffix)] + suffix
        if candidate not in taken and candidate not in existing.values():
            return candidate
        counter += 1


def _compensate_orphan_tool_uses(messages: list[dict[str, Any]]) -> None:
    """Insert synthetic error ToolResultMessages for tool_use blocks left unanswered.

    Compaction never cuts a pair, but manual history edits and cross-provider
    session switches both produce orphans; every protocol rejects them.
    """
    answered: set[str] = set()
    for message in messages:
        answered |= tool_result_ids(message)

    index = 0
    while index < len(messages):
        message = messages[index]
        orphans = [b for b in tool_use_blocks(message) if str(b.get("id", "")) not in answered]
        if not orphans:
            index += 1
            continue
        synthetic = [
            tool_result_message(
                str(block["id"]),
                "[system] No result was provided for this tool call (history was "
                "truncated or edited). Treat the action as not performed.",
                tool_name=str(block.get("name", "")),
                is_error=True,
            )
            for block in orphans
        ]
        insertion = index + 1
        while insertion < len(messages) and messages[insertion].get("role") in (
            "tool_result",
            "toolResult",
        ):
            insertion += 1
        messages[insertion:insertion] = [dict(msg) for msg in synthetic]
        answered |= {str(b["id"]) for b in orphans}
        index = insertion + len(synthetic)


def _merge_consecutive_user_messages(messages: list[dict[str, Any]]) -> None:
    """Merge consecutive user messages so the history alternates strictly."""
    merged: list[dict[str, Any]] = []
    for message in messages:
        previous = merged[-1] if merged else None
        if (
            previous is not None
            and message.get("role") == "user"
            and previous.get("role") == "user"
        ):
            prev_content = previous.get("content")
            next_content = message.get("content")
            if isinstance(prev_content, str) and isinstance(next_content, str):
                previous["content"] = prev_content + "\n\n" + next_content
                continue
            if isinstance(prev_content, str):
                prev_blocks: list[Any] | None = (
                    [{"type": "text", "text": prev_content}] if prev_content else []
                )
            elif isinstance(prev_content, list):
                prev_blocks = list(prev_content)
            else:
                prev_blocks = None
            if isinstance(next_content, str):
                next_blocks: list[Any] | None = (
                    [{"type": "text", "text": next_content}] if next_content else []
                )
            elif isinstance(next_content, list):
                next_blocks = list(next_content)
            else:
                next_blocks = None
            if prev_blocks is not None and next_blocks is not None:
                previous["content"] = [*prev_blocks, *next_blocks]
                continue
        merged.append(message)
    messages[:] = merged


def orphan_tool_use_ids(messages: Sequence[Mapping[str, Any]]) -> set[str]:
    """Return tool_use ids with no matching tool_result (diagnostic helper)."""
    answered: set[str] = set()
    for message in messages:
        answered |= tool_result_ids(message)
    orphans: set[str] = set()
    for message in messages:
        orphans |= tool_use_ids(message) - answered
    return orphans
