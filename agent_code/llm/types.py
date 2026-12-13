"""Canonical message format: typed message union, convert_to_llm boundary, and block helpers.

Conversation transcripts use the ``AgentMessage`` union:
``SystemMessage | UserMessage | AssistantMessage | ToolResultMessage | CustomMessage``.
At the provider boundary, ``convert_to_llm`` projects ``AgentMessage`` records into
LLM-compatible ``Message`` records (``SystemMessage | UserMessage | AssistantMessage | ToolResultMessage``),
converting ``CustomMessage`` entries to user messages (or dropping excluded ones) and
filtering out UI-only records. ``ToolResultMessage`` is a standalone message role rather
than a content block stuffed into a user message.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal, NotRequired, TypedDict


class SystemMessage(TypedDict):
    """System instruction message in the conversation transcript."""

    role: Literal["system"]
    content: str | list[dict[str, Any]]
    timestamp: NotRequired[int | float | str]


class UserMessage(TypedDict):
    """User prompt message in the conversation transcript."""

    role: Literal["user"]
    content: str | list[dict[str, Any]]
    timestamp: NotRequired[int | float | str]


class AssistantMessage(TypedDict):
    """Assistant response message carrying text, thinking, and tool_use blocks."""

    role: Literal["assistant"]
    content: str | list[dict[str, Any]]
    provider: NotRequired[str]
    model: NotRequired[str]
    stop_reason: NotRequired[str]
    usage: NotRequired[Any]
    error_message: NotRequired[str]
    timestamp: NotRequired[int | float | str]
    duration_ms: NotRequired[int | float]


class ToolResultMessage(TypedDict):
    """Standalone tool execution result message paired with a prior tool call."""

    role: Literal["tool_result"]
    tool_call_id: str
    tool_name: NotRequired[str]
    content: str | list[dict[str, Any]]
    is_error: bool
    details: NotRequired[Any]
    structured_content: NotRequired[Any]
    usage: NotRequired[Any]
    duration_ms: NotRequired[int | float]
    outcome: NotRequired[str]
    timestamp: NotRequired[int | float | str]


class CustomMessage(TypedDict):
    """Extension or product-injected message converted at the ``convert_to_llm`` boundary."""

    role: Literal["custom"]
    custom_type: str
    content: str | list[dict[str, Any]]
    display: bool
    details: NotRequired[Any]
    exclude_from_context: NotRequired[bool]
    timestamp: NotRequired[int | float | str]


Message = SystemMessage | UserMessage | AssistantMessage | ToolResultMessage
AgentMessage = Message | CustomMessage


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


# ---- Message-level constructors ----------------------------------------------


def system_message(content: str | list[dict[str, Any]]) -> dict[str, Any]:
    """Build a canonical system message."""
    msg: SystemMessage = {"role": "system", "content": content}
    return dict(msg)


def user_message(content: str | list[dict[str, Any]]) -> dict[str, Any]:
    """Build a canonical user message (plain text or content block list)."""
    msg: UserMessage = {"role": "user", "content": content}
    return dict(msg)


def assistant_message(
    content: list[dict[str, Any]] | str,
    *,
    provider: str = "",
    model: str = "",
    stop_reason: str = "",
    usage: Any = None,
    error_message: str = "",
) -> dict[str, Any]:
    """Build a canonical assistant message from content blocks or text."""
    msg: AssistantMessage = {"role": "assistant", "content": content}
    if provider:
        msg["provider"] = provider
    if model:
        msg["model"] = model
    if stop_reason:
        msg["stop_reason"] = stop_reason
    if usage is not None:
        msg["usage"] = usage
    if error_message:
        msg["error_message"] = error_message
    return dict(msg)


def tool_result_message(
    tool_call_id: str,
    content: str | list[dict[str, Any]],
    *,
    tool_name: str = "",
    is_error: bool = False,
    details: Any = None,
    structured_content: Any = None,
    usage: Any = None,
    duration_ms: int | float | None = None,
    outcome: str = "",
) -> dict[str, Any]:
    """Build a standalone canonical ``ToolResultMessage``."""
    msg: ToolResultMessage = {
        "role": "tool_result",
        "tool_call_id": tool_call_id,
        "content": content,
        "is_error": is_error,
    }
    if tool_name:
        msg["tool_name"] = tool_name
    if details is not None:
        msg["details"] = details
    if structured_content is not None:
        msg["structured_content"] = structured_content
    if usage is not None:
        msg["usage"] = usage
    if duration_ms is not None:
        msg["duration_ms"] = duration_ms
    if outcome:
        msg["outcome"] = outcome
    return dict(msg)


def custom_message(
    custom_type: str,
    content: str | list[dict[str, Any]],
    *,
    display: bool = True,
    details: Any = None,
    exclude_from_context: bool = False,
) -> dict[str, Any]:
    """Build a ``CustomMessage`` for product/extension context injection."""
    msg: CustomMessage = {
        "role": "custom",
        "custom_type": custom_type,
        "content": content,
        "display": display,
    }
    if details is not None:
        msg["details"] = details
    if exclude_from_context:
        msg["exclude_from_context"] = True
    return dict(msg)


# ---- convert_to_llm boundary -------------------------------------------------


def convert_to_llm(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Project ``AgentMessage`` records into LLM-compatible ``Message`` dicts.

    - ``system``, ``user``, ``assistant``, and ``tool_result`` messages pass through.
    - ``custom`` messages convert to ``user`` messages unless ``exclude_from_context`` is True.
    - Any other role (e.g. UI-only notifications) is filtered out.
    """
    converted: list[dict[str, Any]] = []
    for raw in messages:
        if not isinstance(raw, Mapping):
            continue
        role = raw.get("role")
        if role in ("system", "user", "assistant", "tool_result"):
            converted.append(dict(raw))
        elif role == "toolResult":
            normalized = dict(raw)
            normalized["role"] = "tool_result"
            if "tool_call_id" not in normalized and "toolCallId" in normalized:
                normalized["tool_call_id"] = normalized.pop("toolCallId")
            converted.append(normalized)
        elif role == "custom":
            if raw.get("exclude_from_context"):
                continue
            user_msg: dict[str, Any] = {
                "role": "user",
                "content": raw.get("content", ""),
            }
            if "timestamp" in raw:
                user_msg["timestamp"] = raw["timestamp"]
            converted.append(user_msg)
    return converted


def default_convert_to_llm(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Default ``convert_to_llm`` implementation for the core agent loop."""
    return convert_to_llm(messages)


def content_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]]:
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
    """Build an Anthropic wire ``tool_result`` content block."""
    return {
        "type": "tool_result",
        "tool_use_id": tool_call_id,
        "content": content,
        "is_error": is_error,
    }


# ---- Block & ID extraction ----------------------------------------------------


def tool_use_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return all ``tool_use`` blocks in an assistant message."""
    if message.get("role") != "assistant":
        return []
    return [b for b in content_blocks(message) if b.get("type") == "tool_use"]


def tool_result_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return ``tool_result`` blocks in a message (or a synthesized block for ``ToolResultMessage``)."""
    role = message.get("role")
    if role in ("tool_result", "toolResult"):
        call_id = str(
            message.get("tool_call_id")
            or message.get("tool_use_id")
            or message.get("toolCallId")
            or ""
        )
        return [
            {
                "type": "tool_result",
                "tool_use_id": call_id,
                "content": tool_result_text(message),
                "is_error": bool(message.get("is_error", False)),
            }
        ]
    if role != "user":
        return []
    return [b for b in content_blocks(message) if b.get("type") == "tool_result"]


def tool_result_text(message: Mapping[str, Any]) -> str:
    """Extract the plain-text observation from a ``ToolResultMessage`` or content block list."""
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = [
            str(b.get("text", ""))
            for b in content
            if isinstance(b, Mapping) and b.get("type") == "text"
        ]
        return "\n".join(parts)
    return "" if content is None else str(content)


def thinking_blocks(message: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Return all ``thinking`` blocks in a message."""
    return [b for b in content_blocks(message) if b.get("type") == "thinking"]


def text_from_message(message: Mapping[str, Any]) -> str:
    """Join all ``text`` block contents of a message (or return its string content)."""
    content = message.get("content")
    if isinstance(content, str):
        return content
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


def tool_use_ids(message: Mapping[str, Any]) -> set[str]:
    """Return all tool_use block IDs from an assistant message."""
    return {
        str(b["id"]) for b in tool_use_blocks(message) if b.get("id")
    }


def tool_result_ids(message: Mapping[str, Any]) -> set[str]:
    """Return all tool call IDs answered by a ``ToolResultMessage`` (or legacy user message)."""
    role = message.get("role")
    if role in ("tool_result", "toolResult"):
        call_id = (
            message.get("tool_call_id")
            or message.get("tool_use_id")
            or message.get("toolCallId")
        )
        return {str(call_id)} if call_id else set()
    return {
        str(b["tool_use_id"])
        for b in tool_result_blocks(message)
        if b.get("tool_use_id")
    }


# ---- Block surgery ------------------------------------------------------------


def rename_tool_use_ids(message: Any, mapping: dict[str, str]) -> None:
    """Rewrite ``tool_use`` block ids in place; the caller must rewrite the matching
    ``ToolResultMessage`` (or ``tool_result`` blocks) with the same mapping in the same pass."""
    for block in tool_use_blocks(message):
        old = block.get("id")
        if isinstance(old, str) and old in mapping:
            block["id"] = mapping[old]


def rename_tool_result_ids(message: Any, mapping: dict[str, str]) -> None:
    """Rewrite ``ToolResultMessage`` ``tool_call_id`` (or legacy ``tool_use_id``) values in place."""
    role = message.get("role")
    if role in ("tool_result", "toolResult"):
        for key in ("tool_call_id", "tool_use_id", "toolCallId"):
            old = message.get(key)
            if isinstance(old, str) and old in mapping:
                message[key] = mapping[old]
        return
    for block in tool_result_blocks(message):
        old = block.get("tool_use_id")
        if isinstance(old, str) and old in mapping:
            block["tool_use_id"] = mapping[old]


# ---- Serialization helpers ----------------------------------------------------


def dump_arguments(arguments: dict[str, Any]) -> str:
    """Serialize tool arguments deterministically for wire transmission."""
    return json.dumps(arguments, ensure_ascii=False, default=str)


# ---- Assistant message provenance ---------------------------------------------


def set_provenance(message: Any, provider: str, model: str) -> dict[str, Any]:
    """Attach source ``provider``/``model`` metadata to an assistant message.

    The transform layer uses this to decide thinking-replay eligibility. Session
    serialization preserves these fields because they live inside the message dict.
    """
    if provider:
        message["provider"] = provider
    if model:
        message["model"] = model
    return message


def message_provenance(message: Mapping[str, Any]) -> tuple[str | None, str | None]:
    """Return the ``(provider, model)`` recorded on an assistant message, if any."""
    provider = message.get("provider")
    model = message.get("model")
    return (
        str(provider) if isinstance(provider, str) and provider else None,
        str(model) if isinstance(model, str) and model else None,
    )
