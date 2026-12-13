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


def _normalize_tool_call_ids(
    messages: list[dict[str, Any]],
    constraints: ProtocolConstraints,
) -> dict[str, str]:
    """Rewrite tool-call ids that violate the protocol pattern; returns the mapping."""
    pattern = re.compile(constraints.tool_call_id_pattern)
    mapping: dict[str, str] = {}
    for message in messages:
        for block in tool_use_blocks(message):
            old = str(block.get("id", ""))
            if not old or (
                pattern.fullmatch(old) and len(old) <= constraints.max_tool_call_id_length
            ):
                continue
            mapping.setdefault(old, _make_compliant_id(old, constraints, mapping))
        for old in tool_result_ids(message):
            if old in mapping:
                continue
            if not pattern.fullmatch(old) or len(old) > constraints.max_tool_call_id_length:
                mapping.setdefault(old, _make_compliant_id(old, constraints, mapping))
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
) -> str:
    """Derive a protocol-compliant, collision-free id from an arbitrary original id."""
    sanitized = re.sub(r"[^a-zA-Z0-9_-]", "_", original)
    base = sanitized[: constraints.max_tool_call_id_length - 10].lstrip("_-") or "call"
    candidate = f"{base}_{len(existing):04d}"
    taken = set(existing.values())
    while candidate in taken:
        candidate = f"{candidate}x"
    return candidate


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
        if (
            merged
            and message.get("role") == "user"
            and merged[-1].get("role") == "user"
            and isinstance(message.get("content"), str)
            and isinstance(merged[-1].get("content"), str)
        ):
            merged[-1]["content"] = merged[-1]["content"] + "\n\n" + message["content"]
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
