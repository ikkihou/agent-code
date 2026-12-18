"""OpenAI Chat Completions protocol adapter (httpx, hand-written).

One adapter serves the whole OpenAI-compatible ecosystem: OpenAI itself, DeepSeek,
Qwen, Kimi, local vLLM/llama.cpp — a new vendor is a different base_url and model
catalog, not new protocol code.

Conversion map (canonical -> Chat Completions):
- ``system`` argument becomes a leading ``role:"system"`` message.
- assistant ``tool_use`` blocks become a ``tool_calls`` array on one message;
  thinking blocks are dropped (the API cannot replay them).
- ``tool_result`` blocks become standalone ``role:"tool"`` messages.
Response direction normalizes stop reasons and usage back into canonical form.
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
    "length": "max_tokens",
    "tool_calls": "tool_use",
    "function_call": "tool_use",
    "content_filter": "refusal",
}



class OpenAICompletionsProvider:
    """Chat Completions streaming provider speaking to any OpenAI-compatible endpoint."""

    constraints = ProtocolConstraints(
        provider="openai",
        replay_thinking="never",
        supports_consecutive_user_messages=True,
    )

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = "https://api.openai.com/v1",
        max_tokens: int = 4096,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        self.model = model
        self.api_key = api_key
        self.base_url = base_url.rstrip("/")
        self.max_tokens = max_tokens
        self.extra_headers = extra_headers or {}

    # ---- request conversion -------------------------------------------------

    def _build_request(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None,
        system: str | None,
    ) -> dict[str, Any]:
        """Convert canonical history into a Chat Completions request payload."""
        outbound: list[dict[str, Any]] = []
        if system:
            outbound.append({"role": "system", "content": system})

        for message in messages:
            role = message.get("role")
            if role == "system":
                outbound.append({"role": "system", "content": text_from_message(message)})
                continue
            if role in ("tool_result", "toolResult"):
                call_id = str(
                    message.get("tool_call_id")
                    or message.get("tool_use_id")
                    or message.get("toolCallId")
                    or ""
                )
                outbound.append(
                    {
                        "role": "tool",
                        "tool_call_id": call_id,
                        "content": tool_result_text(message),
                    }
                )
                continue
            content = message.get("content")
            if isinstance(content, str):
                outbound.append({"role": role, "content": content})
                continue

            text_parts: list[str] = []
            tool_calls: list[dict[str, Any]] = []
            tool_results: list[dict[str, Any]] = []
            for block in content_blocks(message):
                match block.get("type"):
                    case "text":
                        text_parts.append(str(block.get("text", "")))
                    case "thinking":
                        pass  # not replayable in Chat Completions
                    case "tool_use":
                        tool_calls.append(
                            {
                                "id": str(block.get("id", "")),
                                "type": "function",
                                "function": {
                                    "name": str(block.get("name", "")),
                                    "arguments": json.dumps(
                                        block.get("input", {}), ensure_ascii=False
                                    ),
                                },
                            }
                        )
                    case "tool_result":
                        tool_results.append(block)

            if role == "assistant":
                assistant_msg: dict[str, Any] = {}
                text = "\n".join(text_parts)
                if text:
                    assistant_msg["content"] = text
                else:
                    assistant_msg["content"] = None
                if tool_calls:
                    assistant_msg["tool_calls"] = tool_calls
                outbound.append({"role": "assistant", **assistant_msg})
            elif role == "user":
                if tool_results:
                    for block in tool_results:
                        outbound.append(
                            {
                                "role": "tool",
                                "tool_call_id": str(block.get("tool_use_id", "")),
                                "content": str(block.get("content", "")),
                            }
                        )
                text = "\n".join(text_parts)
                if text or not tool_results:
                    outbound.append({"role": "user", "content": text})
            elif tool_results:
                for block in tool_results:
                    outbound.append(
                        {
                            "role": "tool",
                            "tool_call_id": str(block.get("tool_use_id", "")),
                            "content": str(block.get("content", "")),
                        }
                    )

        payload: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": outbound,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if tools:
            payload["tools"] = [
                {
                    "type": "function",
                    "function": {
                        "name": tool.name,
                        "description": tool.description,
                        "parameters": tool.parameters,
                    },
                }
                for tool in tools
            ]
        return payload

    # ---- response conversion --------------------------------------------------

    def _usage(self, raw: dict[str, Any] | None) -> TokenUsage | None:
        if not isinstance(raw, dict) or not raw:
            return None
        details = raw.get("prompt_tokens_details")
        if not isinstance(details, dict):
            details = {}
        cached = safe_int(details.get("cached_tokens"))
        input_tokens = safe_int(raw.get("prompt_tokens"))
        output_tokens = safe_int(raw.get("completion_tokens"))
        if not input_tokens and not output_tokens and not cached:
            return None
        return TokenUsage(
            input_tokens=input_tokens,
            cache_read_tokens=cached,
            output_tokens=output_tokens,
        )

    def _final_response(
        self,
        tool_call_acc: dict[int, dict[str, Any]],
        text_parts: list[str],
        finish_reason: str | None,
        usage_raw: dict[str, Any] | None,
    ) -> ModelResponse:
        """Assemble the canonical ModelResponse from accumulated stream state."""
        content: list[dict[str, Any]] = []
        text = "".join(text_parts)
        if text:
            content.append({"type": "text", "text": text})
        tool_calls: list[ToolCall] = []
        for index in sorted(tool_call_acc):
            entry = tool_call_acc[index]
            parsed, parse_error = parse_tool_arguments(entry.get("arguments", ""))
            call = ToolCall(
                id=str(entry.get("id", f"call_{index}")),
                name=str(entry.get("name", "")),
                arguments=parsed if parsed is not None else {},
                arguments_error=parse_error,
            )
            tool_calls.append(call)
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
            stop_reason=_STOP_REASON_MAP.get(finish_reason or "stop", "end_turn"),
            usage=self._usage(usage_raw),
        )

    # ---- streaming ---------------------------------------------------------------

    async def complete_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Stream one Chat Completions completion, aborting within one poll interval."""
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        payload = self._build_request(messages, tools, system)
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
            **self.extra_headers,
        }
        text_parts: list[str] = []
        tool_call_acc: dict[int, dict[str, Any]] = {}
        finish_reason: str | None = None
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
                    f"{self.base_url}/chat/completions",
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
                            chunk = sse.json()
                        except json.JSONDecodeError:
                            continue
                        usage_raw = chunk.get("usage") or usage_raw
                        choices = chunk.get("choices") or []
                        if not choices:
                            continue
                        choice = choices[0]
                        if choice.get("finish_reason"):
                            finish_reason = choice["finish_reason"]
                        delta = choice.get("delta") or {}
                        if delta.get("content"):
                            text_parts.append(delta["content"])
                            yield ModelStreamEvent(
                                type="text_delta", text=delta["content"]
                            )
                        for tc in delta.get("tool_calls") or []:
                            index = safe_int(tc.get("index"), 0)
                            entry = tool_call_acc.setdefault(
                                index, {"id": "", "name": "", "arguments": ""}
                            )
                            if tc.get("id"):
                                entry["id"] = tc["id"]
                            fn = tc.get("function") or {}
                            if fn.get("name"):
                                entry["name"] = fn["name"]
                            if fn.get("arguments"):
                                entry["arguments"] += fn["arguments"]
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
            response=self._final_response(tool_call_acc, text_parts, finish_reason, usage_raw),
        )
