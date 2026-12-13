"""Canonical message format: Anthropic wire shapes plus block construction helpers.

The canonical format is the Anthropic wire format (text / thinking / tool_use blocks
in assistant messages, tool_result blocks in user messages). Every protocol adapter
must normalize its responses back into this shape so compaction, session persistence,
and cross-provider replay work unchanged.

Adapters must not hand-craft content block dicts; they use the constructors below.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any


@dataclass
class ToolCall:
    """Single tool invocation requested by the model.

    ``arguments_error`` is set when the model's argument text was not a usable JSON
    object. ``arguments`` is then empty and the error quotes what was received, so
    the call can be reported as malformed instead of as "you forgot the arguments".
    """

    id: str
    name: str
    arguments: dict[str, Any]
    arguments_error: str | None = None


# ---- Message-level helpers ---------------------------------------------------


def user_message(content: str | list[dict[str, Any]]) -> dict[str, Any]:
    """Build a canonical user message (plain text or content block list)."""
    return {"role": "user", "content": content}


def assistant_message(content: list[dict[str, Any]]) -> dict[str, Any]:
    """Build a canonical assistant message from content blocks."""
    return {"role": "assistant", "content": content}


def content_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract dict content blocks from a message; plain-text content returns empty."""
    content = message.get("content")
    if not isinstance(content, list):
        return []
    return [block for block in content if isinstance(block, dict)]


# ---- Block constructors -------------------------------------------------------


def make_text_block(text: str) -> dict[str, Any]:
    """Build a canonical ``text`` content block."""
    return {"type": "text", "text": text}


def make_thinking_block(thinking: str, signature: str = "") -> dict[str, Any]:
    """Build a canonical ``thinking`` block.

    ``signature`` carries provider-specific replay data (Anthropic signature,
    OpenAI Responses ``encrypted_content``, Gemini thought signature) so the
    canonical format needs no per-provider fields.
    """
    block: dict[str, Any] = {"type": "thinking", "thinking": thinking}
    if signature:
        block["signature"] = signature
    return block


def make_tool_use_block(call: ToolCall) -> dict[str, Any]:
    """Build a canonical ``tool_use`` content block from a ToolCall."""
    return {
        "type": "tool_use",
        "id": call.id,
        "name": call.name,
        "input": call.arguments,
    }


def make_tool_result_block(
    tool_call_id: str,
    content: str,
    *,
    is_error: bool = False,
) -> dict[str, Any]:
    """Build a canonical ``tool_result`` content block."""
    return {
        "type": "tool_result",
        "tool_use_id": tool_call_id,
        "content": content,
        "is_error": is_error,
    }


# ---- Block extraction ---------------------------------------------------------


def tool_use_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all ``tool_use`` blocks in an assistant message."""
    if message.get("role") != "assistant":
        return []
    return [b for b in content_blocks(message) if b.get("type") == "tool_use"]


def tool_result_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all ``tool_result`` blocks in a user message."""
    if message.get("role") != "user":
        return []
    return [b for b in content_blocks(message) if b.get("type") == "tool_result"]


def thinking_blocks(message: dict[str, Any]) -> list[dict[str, Any]]:
    """Return all ``thinking`` blocks in a message."""
    return [b for b in content_blocks(message) if b.get("type") == "thinking"]


def text_from_message(message: dict[str, Any]) -> str:
    """Join all ``text`` block contents of a message."""
    parts = [
        str(b.get("text", ""))
        for b in content_blocks(message)
        if b.get("type") == "text"
    ]
    return "\n".join(part for part in parts if part)


def calls_from_blocks(blocks: list[dict[str, Any]]) -> list[ToolCall]:
    """Convert ``tool_use`` blocks into ToolCall objects (non-dict input becomes empty)."""
    return [
        ToolCall(
            id=str(b.get("id", "")),
            name=str(b.get("name", "")),
            arguments=b["input"] if isinstance(b.get("input"), dict) else {},
        )
        for b in blocks
    ]


def tool_use_ids(message: dict[str, Any]) -> set[str]:
    """Return all tool_use block IDs from an assistant message."""
    return {
        str(b["id"]) for b in tool_use_blocks(message) if b.get("id")
    }


def tool_result_ids(message: dict[str, Any]) -> set[str]:
    """Return all tool_use_id values answered by a user message."""
    return {
        str(b["tool_use_id"])
        for b in tool_result_blocks(message)
        if b.get("tool_use_id")
    }


# ---- Block surgery ------------------------------------------------------------


def rename_tool_use_ids(message: dict[str, Any], mapping: dict[str, str]) -> None:
    """Rewrite ``tool_use`` block ids in place; the caller must rewrite the matching
    ``tool_result`` blocks with the same mapping in the same pass."""
    for block in tool_use_blocks(message):
        old = block.get("id")
        if old in mapping:
            block["id"] = mapping[old]


def rename_tool_result_ids(message: dict[str, Any], mapping: dict[str, str]) -> None:
    """Rewrite ``tool_result`` block ``tool_use_id`` values in place."""
    for block in tool_result_blocks(message):
        old = block.get("tool_use_id")
        if old in mapping:
            block["tool_use_id"] = mapping[old]


# ---- Serialization helpers ----------------------------------------------------


def dump_arguments(arguments: dict[str, Any]) -> str:
    """Serialize tool arguments deterministically for wire transmission."""
    return json.dumps(arguments, ensure_ascii=False, default=str)


# ---- Assistant message provenance -----------------------------------------------


def set_provenance(message: dict[str, Any], provider: str, model: str) -> dict[str, Any]:
    """Attach source ``provider``/``model`` metadata to an assistant message.

    The transform layer uses this to decide thinking-replay eligibility. Session
    serialization preserves these fields because they live inside the message dict.
    """
    if provider:
        message["provider"] = provider
    if model:
        message["model"] = model
    return message


def message_provenance(message: dict[str, Any]) -> tuple[str | None, str | None]:
    """Return the ``(provider, model)`` recorded on an assistant message, if any."""
    provider = message.get("provider")
    model = message.get("model")
    return (
        str(provider) if isinstance(provider, str) and provider else None,
        str(model) if isinstance(model, str) and model else None,
    )
