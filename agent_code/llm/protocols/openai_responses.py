"""OpenAI Responses protocol adapter (stateless mode, httpx hand-written).

Only the stateless mode is implemented: every request replays the full input item
list, because server-side conversation state (``store``/``previous_response_id``)
would anchor sessions to the vendor and conflict with local session persistence.

Reasoning replay: Responses returns reasoning items carrying ``encrypted_content``;
the canonical thinking block's ``signature`` slot stores that payload, so the
transform layer can replay it without per-provider fields.
"""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx

from ...context import TokenUsage
from ..base import (
    CancellationSignal,
    ModelRequestAborted,
    ModelResponse,
    ModelStreamEvent,
)
from ..transform import ProtocolConstraints
from ..types import ToolCall, content_blocks, text_from_message, tool_result_text
from ..validation import parse_tool_arguments
from ._retry import send_with_retry
from ._sse import iter_sse_events, openai_done
from ._usage import safe_int

_CONNECT_TIMEOUT_S = 10.0
_READ_TIMEOUT_S = 600.0

_STOP_REASON_MAP = {
    "stop": "end_turn",
    "max_output_tokens": "max_tokens",
    "incomplete": "max_tokens",
    "tool_calls": "tool_use",
}


class OpenAIResponsesProvider:
    """Responses API streaming provider in stateless mode (OpenAI only, not compat vendors)."""

    constraints = ProtocolConstraints(
        provider="openai-responses",
        replay_thinking="same_model",
        max_tool_call_id_length=450,
    )

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        max_output_tokens: int = 4096,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_output_tokens = max_output_tokens

    # ---- request conversion ------------------------------------------------

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None,
        system: str | None,
    ) -> dict[str, Any]:
        """Convert canonical history into a Responses API request payload."""
        items: list[dict[str, Any]] = []
        if system:
            items.append({"role": "system", "content": system})

        for message in messages:
            role = message.get("role")
            if role == "system":
                items.append({"role": "system", "content": text_from_message(message)})
                continue
            if role in ("tool_result", "toolResult"):
                call_id = str(
                    message.get("tool_call_id")
                    or message.get("tool_use_id")
                    or message.get("toolCallId")
                    or ""
                )
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": call_id,
                        "output": tool_result_text(message),
                    }
                )
                continue
            content = message.get("content")
            if isinstance(content, str):
                item_type = "message"
                items.append(
                    {
                        "type": item_type,
                        "role": role,
                        "content": content,
                    }
                )
                continue

            text_parts: list[str] = []
            reasoning: list[dict[str, Any]] = []
            function_calls: list[dict[str, Any]] = []
            outputs: list[dict[str, Any]] = []
            for block in content_blocks(message):
                match block.get("type"):
                    case "text":
                        text_parts.append(str(block.get("text", "")))
                    case "thinking":
                        signature = str(block.get("signature", ""))
                        if signature:
                            reasoning.append(
                                {
                                    "type": "reasoning",
                                    "summary": [],
                                    "encrypted_content": signature,
                                }
                            )
                    case "tool_use":
                        function_calls.append(
                            {
                                "type": "function_call",
                                "call_id": str(block.get("id", "")),
                                "name": str(block.get("name", "")),
                                "arguments": json.dumps(
                                    block.get("input", {}), ensure_ascii=False
                                ),
                            }
                        )
                    case "tool_result":
                        outputs.append(block)

            if reasoning:
                items.extend(reasoning)
            text = "\n".join(text_parts)
            if text:
                items.append(
                    {
                        "type": "message",
                        "role": role,
                        "content": text,
                    }
                )
            items.extend(function_calls)
            for block in outputs:
                items.append(
                    {
                        "type": "function_call_output",
                        "call_id": str(block.get("tool_use_id", "")),
                        "output": str(block.get("content", "")),
                    }
                )

        payload: dict[str, Any] = {
            "model": self.model,
            "max_output_tokens": self.max_output_tokens,
            "input": items,
            "store": False,
            "stream": True,
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "name": tool.name,
                    "description": tool.description,
                    "parameters": tool.parameters,
                }
                for tool in tools
            ]
        return payload

    # ---- response conversion -------------------------------------------------

    def _usage(self, raw: dict[str, Any] | None) -> TokenUsage | None:
        if not isinstance(raw, dict) or not raw:
            return None
        input_tokens = safe_int(raw.get("input_tokens"))
        output_tokens = safe_int(raw.get("output_tokens"))
        details = raw.get("input_tokens_details")
        if not isinstance(details, dict):
            details = {}
        cached = safe_int(details.get("cached_tokens"))
        if not input_tokens and not output_tokens and not cached:
            return None
        return TokenUsage(
            input_tokens=input_tokens,
            cache_read_tokens=cached,
            output_tokens=output_tokens,
        )

    def _final_response(
        self,
        text_parts: list[str],
        tool_calls: list[ToolCall],
        reasoning_content: list[dict[str, Any]],
        stop_type: str | None,
        usage_raw: dict[str, Any] | None,
    ) -> ModelResponse:
        """Assemble the canonical ModelResponse from accumulated stream state."""
        content: list[dict[str, Any]] = []
        content.extend(reasoning_content)
        text = "".join(text_parts)
        if text:
            content.append({"type": "text", "text": text})
        for call in tool_calls:
            content.append(
                {
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": call.arguments,
                }
            )
        return ModelResponse(
            text=text or None,
            tool_calls=tool_calls or None,
            assistant_content=content or None,
            stop_reason=_STOP_REASON_MAP.get(stop_type or "stop", "end_turn"),
            usage=self._usage(usage_raw),
        )

    # ---- streaming -------------------------------------------------------------

    async def complete_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Stream one Responses completion, aborting within one poll interval."""
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        payload = self._build_request(messages, tools, system)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        text_parts: list[str] = []
        tool_calls: list[ToolCall] = []
        arguments_acc: dict[int, list[str]] = {}
        pending_calls: dict[int, dict[str, Any]] = {}
        reasoning_content: list[dict[str, Any]] = []
        stop_type: str | None = None
        usage_raw: dict[str, Any] | None = None

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=_CONNECT_TIMEOUT_S,
                    read=_READ_TIMEOUT_S,
                    write=_CONNECT_TIMEOUT_S,
                    pool=_CONNECT_TIMEOUT_S,
                ),
            ) as client:
                request = client.build_request(
                    "POST",
                    f"{self.base_url}/responses",
                    json=payload,
                    headers=headers,
                )
                response = await send_with_retry(client, request, signal=signal)
                try:
                    response.raise_for_status()
                    async for sse in iter_sse_events(response, signal=signal):
                        if signal is not None and signal.is_set():
                            raise ModelRequestAborted()
                        if openai_done(sse.data):
                            break
                        try:
                            event = sse.json()
                        except json.JSONDecodeError:
                            continue
                        event_type = event.get("type", "")

                        if event_type == "response.output_text.delta":
                            delta = str(event.get("delta", ""))
                            text_parts.append(delta)
                            yield ModelStreamEvent(type="text_delta", text=delta)
                        elif event_type == "response.reasoning_summary_text.delta":
                            pass  # summaries are display-only; replay uses encrypted_content
                        elif event_type == "response.output_item.added":
                            item = event.get("item") or {}
                            if item.get("type") == "function_call":
                                output_index = safe_int(event.get("output_index"), 0)
                                pending_calls[output_index] = {
                                    "call_id": str(item.get("call_id", "")),
                                    "name": str(item.get("name", "")),
                                }
                            elif item.get("type") == "reasoning":
                                signature = str(item.get("encrypted_content", ""))
                                if signature:
                                    reasoning_content.append(
                                        {
                                            "type": "thinking",
                                            "thinking": "",
                                            "signature": signature,
                                        }
                                    )
                        elif event_type == "response.function_call_arguments.delta":
                            output_index = safe_int(event.get("output_index"), 0)
                            arguments_acc.setdefault(output_index, []).append(
                                str(event.get("delta", ""))
                            )
                        elif event_type == "response.output_item.done":
                            item = event.get("item") or {}
                            if item.get("type") == "function_call":
                                output_index = safe_int(event.get("output_index"), 0)
                                pending = pending_calls.pop(
                                    output_index,
                                    {
                                        "call_id": str(item.get("call_id", "")),
                                        "name": str(item.get("name", "")),
                                    },
                                )
                                arguments = "".join(arguments_acc.pop(output_index, []))
                                parsed, parse_error = parse_tool_arguments(arguments)
                                tool_calls.append(
                                    ToolCall(
                                        id=str(pending.get("call_id", "")),
                                        name=str(pending.get("name", "")),
                                        arguments=parsed if parsed is not None else {},
                                        arguments_error=parse_error,
                                    )
                                )
                        elif event_type == "response.completed":
                            response_obj = event.get("response") or {}
                            usage_raw = response_obj.get("usage")
                            stop_type = str(
                                (response_obj.get("status") or "stop")
                            )
                            incomplete = response_obj.get("incomplete_details") or {}
                            if incomplete.get("reason"):
                                stop_type = str(incomplete["reason"])
                finally:
                    await response.aclose()
        except (ModelRequestAborted, asyncio.CancelledError):
            raise
        except Exception:
            if signal is not None and signal.is_set():
                raise ModelRequestAborted() from None
            raise

        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        yield ModelStreamEvent(
            type="completed",
            response=self._final_response(
                text_parts, tool_calls, reasoning_content, stop_type, usage_raw
            ),
        )
