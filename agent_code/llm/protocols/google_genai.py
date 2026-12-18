"""Google Gemini generateContent protocol adapter (AI Studio, httpx hand-written).

AI Studio and Vertex share this protocol and differ only in endpoint and auth; this
module implements AI Studio (API key). Conversion map:

- ``system`` argument goes to the separate ``systemInstruction`` field.
- assistant ``tool_use`` blocks become ``functionCall`` parts; thinking blocks keep
  their signature slot for Gemini's thought-signature replay.
- ``tool_result`` blocks become ``functionResponse`` parts on a ``user``-role entry.
- stop reasons map ``MAX_TOKENS`` -> ``max_tokens``, ``STOP`` -> ``end_turn``.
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
from ..validation import coerce_tool_arguments
from ._retry import send_with_retry
from ._sse import iter_sse_events
from ._usage import safe_int

_CONNECT_TIMEOUT_S = 10.0
_READ_TIMEOUT_S = 600.0
_DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta"

_STOP_REASON_MAP = {
    "STOP": "end_turn",
    "MAX_TOKENS": "max_tokens",
    "SAFETY": "refusal",
    "RECITATION": "refusal",
}


class GoogleGenAIProvider:
    """Gemini streaming provider speaking generateContent against AI Studio."""

    constraints = ProtocolConstraints(
        provider="google",
        replay_thinking="same_model",
        supports_consecutive_user_messages=False,
    )

    def __init__(
        self,
        model: str,
        api_key: str,
        base_url: str = _DEFAULT_BASE_URL,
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
        """Convert canonical history into a generateContent payload."""
        system_parts: list[str] = [system] if system else []
        contents: list[dict[str, Any]] = []
        for message in messages:
            msg_role = message.get("role")
            if msg_role == "system":
                sys_text = text_from_message(message)
                if sys_text:
                    system_parts.append(sys_text)
                continue
            if msg_role in ("tool_result", "toolResult"):
                tool_name = str(message.get("tool_name", ""))
                part: dict[str, Any] = {
                    "functionResponse": {
                        "name": tool_name,
                        "response": {
                            "result": tool_result_text(message),
                        },
                    }
                }
                if (
                    contents
                    and contents[-1].get("role") == "user"
                    and all(
                        isinstance(p, dict) and "functionResponse" in p
                        for p in contents[-1].get("parts", [])
                    )
                ):
                    contents[-1]["parts"].append(part)
                    _patch_function_response_names(
                        contents[:-1], contents[-1]["parts"], message
                    )
                else:
                    parts_list = [part]
                    _patch_function_response_names(contents, parts_list, message)
                    contents.append({"role": "user", "parts": parts_list})
                continue

            role = "model" if msg_role == "assistant" else "user"
            content = message.get("content")
            if isinstance(content, str):
                contents.append({"role": role, "parts": [{"text": content}]})
                continue

            parts: list[dict[str, Any]] = []
            for block in content_blocks(message):
                match block.get("type"):
                    case "text":
                        parts.append({"text": str(block.get("text", ""))})
                    case "thinking":
                        parts.append(
                            {
                                "text": str(block.get("thinking", "")),
                                "thoughtSignature": str(block.get("signature", "")),
                            }
                        )
                    case "tool_use":
                        parts.append(
                            {
                                "functionCall": {
                                    "name": str(block.get("name", "")),
                                    "args": block.get("input", {}),
                                    "id": str(block.get("id", "")) or None,
                                }
                            }
                        )
                    case "tool_result":
                        parts.append(
                            {
                                "functionResponse": {
                                    "name": "",  # patched below against the matching call
                                    "response": {
                                        "result": str(block.get("content", ""))
                                    },
                                }
                            }
                        )
            if role == "user" and parts and any("functionResponse" in p for p in parts):
                # functionResponse needs the called function's name; pair with history.
                _patch_function_response_names(contents, parts, message)
            contents.append({"role": role, "parts": [p for p in parts if p]})

        payload: dict[str, Any] = {
            "contents": contents,
            "generationConfig": {"maxOutputTokens": self.max_output_tokens},
        }
        combined_system = "\n\n".join(part for part in system_parts if part)
        if combined_system:
            payload["systemInstruction"] = {"parts": [{"text": combined_system}]}
        if tools:
            payload["tools"] = [
                {
                    "functionDeclarations": [
                        {
                            "name": t.name,
                            "description": t.description,
                            "parameters": t.parameters,
                        }
                        for t in tools
                    ]
                }
            ]
        return payload

    # ---- response conversion --------------------------------------------------

    def _usage(self, raw: dict[str, Any] | None) -> TokenUsage | None:
        if not isinstance(raw, dict) or not raw:
            return None
        input_tokens = safe_int(raw.get("promptTokenCount"))
        thoughts = safe_int(raw.get("thoughtsTokenCount"))
        output_tokens = safe_int(raw.get("candidatesTokenCount")) + thoughts
        if not input_tokens and not output_tokens:
            return None
        return TokenUsage(
            input_tokens=input_tokens,
            output_tokens=output_tokens,
        )

    def _final_response(
        self,
        text_parts: list[str],
        thinking_parts: list[dict[str, Any]],
        tool_calls: list[ToolCall],
        finish_reason: str | None,
        usage_raw: dict[str, Any] | None,
    ) -> ModelResponse:
        """Assemble the canonical ModelResponse from accumulated stream state."""
        content: list[dict[str, Any]] = []
        content.extend(thinking_parts)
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
            stop_reason=_STOP_REASON_MAP.get(finish_reason or "STOP", "end_turn"),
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
        """Stream one generateContent completion, aborting within one poll interval."""
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        payload = self._build_request(messages, tools, system)
        url = f"{self.base_url}/models/{self.model}:streamGenerateContent?alt=sse&key={self.api_key}"
        text_parts: list[str] = []
        thinking_parts: list[dict[str, Any]] = []
        tool_calls: list[ToolCall] = []
        finish_reason: str | None = None
        usage_raw: dict[str, Any] | None = None
        call_counter = 0

        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(
                    connect=_CONNECT_TIMEOUT_S,
                    read=_READ_TIMEOUT_S,
                    write=_CONNECT_TIMEOUT_S,
                    pool=_CONNECT_TIMEOUT_S,
                ),
            ) as client:
                request = client.build_request("POST", url, json=payload)
                response = await send_with_retry(client, request, signal=signal)
                try:
                    response.raise_for_status()
                    async for sse in iter_sse_events(response, signal=signal):
                        if signal is not None and signal.is_set():
                            raise ModelRequestAborted()
                        try:
                            event = sse.json()
                        except json.JSONDecodeError:
                            continue
                        usage_raw = event.get("usageMetadata") or usage_raw
                        for candidate in event.get("candidates") or []:
                            if candidate.get("finishReason"):
                                finish_reason = candidate["finishReason"]
                            for part in (candidate.get("content") or {}).get("parts") or []:
                                if "text" in part:
                                    if part.get("thought"):
                                        thinking_parts.append(
                                            {
                                                "type": "thinking",
                                                "thinking": str(part["text"]),
                                                "signature": str(
                                                    part.get("thoughtSignature", "")
                                                ),
                                            }
                                        )
                                    else:
                                        text_parts.append(str(part["text"]))
                                        yield ModelStreamEvent(
                                            type="text_delta", text=str(part["text"])
                                        )
                                elif "functionCall" in part:
                                    fc = part["functionCall"]
                                    call_counter += 1
                                    parsed, parse_error = coerce_tool_arguments(fc.get("args"))
                                    tool_calls.append(
                                        ToolCall(
                                            id=str(fc.get("id") or f"gc_{call_counter}"),
                                            name=str(fc.get("name", "")),
                                            arguments=parsed if parsed is not None else {},
                                            arguments_error=parse_error,
                                        )
                                    )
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
                text_parts, thinking_parts, tool_calls, finish_reason, usage_raw
            ),
        )


def _patch_function_response_names(
    previous_contents: list[dict[str, Any]],
    parts: list[dict[str, Any]],
    result_message: Mapping[str, Any],
) -> None:
    """Fill ``functionResponse.name`` by pairing each result with its prior functionCall.

    Gemini requires the called function's name on the response part. The canonical
    ``tool_result`` block carries only the tool_use id, so the most recent model
    turn's functionCalls (in order) provide the pairing.
    """
    call_names: list[str] = []
    for content in reversed(previous_contents):
        if content.get("role") == "model":
            call_names = [
                str(p["functionCall"]["name"])
                for p in content.get("parts", [])
                if isinstance(p, dict) and "functionCall" in p
            ]
            break
    if not call_names:
        return
    index = 0
    for part in parts:
        if "functionResponse" in part and not part["functionResponse"].get("name"):
            if index < len(call_names):
                part["functionResponse"]["name"] = call_names[index]
                index += 1
    _ = result_message
