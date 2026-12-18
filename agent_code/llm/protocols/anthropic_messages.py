"""Anthropic Messages protocol adapter.

The canonical format *is* the Anthropic wire format, so this adapter is mostly a
pass-through: it maps the shared provider seam onto the official SDK, applies the
thinking budget, and normalizes SDK events into ModelStreamEvent. The SDK stays —
it tracks protocol changes (thinking variants, caching, stop reasons) fastest and
already provides retry/timeout handling. Auth and endpoint are resolved by the
registry from settings.json; the adapter takes them as constructor arguments.
"""

from __future__ import annotations

import asyncio
import contextlib
from collections.abc import AsyncIterator, Mapping, Sequence
from typing import Any

import httpx
from anthropic import AsyncAnthropic

from ...context import TokenUsage
from ..base import (
    _ABORT_POLL_S,
    CancellationSignal,
    ModelRequestAborted,
    ModelResponse,
    ModelStreamEvent,
)
from ..transform import ProtocolConstraints
from ..types import ToolCall, make_tool_result_block, text_from_message, tool_result_text
from ..validation import coerce_tool_arguments, parse_tool_arguments
from ._usage import safe_int

_REQUEST_CONNECT_TIMEOUT_S = 10.0
_REQUEST_READ_TIMEOUT_S = 600.0
_REQUEST_MAX_RETRIES = 2


def _to_anthropic_tools(tools: list[Any]) -> list[dict[str, Any]]:
    """Serialize registered tools into the Anthropic API tool schema format."""
    return [
        {
            "name": tool.name,
            "description": tool.description,
            "input_schema": tool.parameters,
        }
        for tool in tools
    ]


def _content_block_to_dict(block: Any) -> dict[str, Any]:
    """Convert an SDK content block object into a canonical content block dict."""
    if hasattr(block, "model_dump"):
        return block.model_dump(exclude_none=True)
    if hasattr(block, "dict"):
        return block.dict(exclude_none=True)

    data: dict[str, Any] = {"type": block.type}
    for attr in ("text", "id", "name", "input", "thinking", "signature"):
        if hasattr(block, attr):
            data[attr] = getattr(block, attr)
    return data


def _to_token_usage(response: Any) -> TokenUsage | None:
    """Extract token usage counts from an API response object."""
    usage = getattr(response, "usage", None)
    if usage is None:
        return None

    input_tokens = getattr(usage, "input_tokens", None)
    output_tokens = getattr(usage, "output_tokens", None)
    cache_read_tokens = getattr(usage, "cache_read_input_tokens", None)
    if input_tokens is None and output_tokens is None and cache_read_tokens is None:
        return None

    return TokenUsage(
        input_tokens=safe_int(input_tokens),
        cache_read_tokens=safe_int(cache_read_tokens),
        output_tokens=safe_int(output_tokens),
    )


def _tool_arguments(raw: str, parsed_input: object) -> tuple[dict[str, Any], str | None]:
    """Return ``(arguments, error)`` for one ``tool_use`` block.

    ``raw`` is the argument text the stream carried. When the stream sent none (a
    no-argument tool, or a provider that fills ``input`` up front) the SDK's parsed
    value is used. Otherwise ``raw`` is parsed here: the SDK decodes partial JSON
    leniently, so truncated arguments arrive as ``{}`` with no trace of the problem.
    """
    if raw.strip():
        parsed, error = parse_tool_arguments(raw)
    else:
        parsed, error = coerce_tool_arguments(parsed_input)
    return (parsed if parsed is not None else {}), error


def _to_model_response(
    response: Any,
    raw_tool_inputs: dict[int, str] | None = None,
) -> ModelResponse:
    """Convert an Anthropic API message into a canonical ModelResponse."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    assistant_content: list[dict[str, Any]] = []

    for index, block in enumerate(response.content):
        assistant_content.append(_content_block_to_dict(block))
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            arguments, arguments_error = _tool_arguments(
                (raw_tool_inputs or {}).get(index, ""), block.input
            )
            tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=arguments,
                    arguments_error=arguments_error,
                )
            )

    return ModelResponse(
        text="\n".join(text_parts) or None,
        tool_calls=tool_calls or None,
        assistant_content=assistant_content,
        stop_reason=response.stop_reason or "end_turn",
        usage=_to_token_usage(response),
    )


def _input_json_delta(event: Any) -> tuple[int, str] | None:
    """Return ``(index, partial_json)`` when ``event`` carries tool-argument text."""
    if getattr(event, "type", None) != "content_block_delta":
        return None
    delta = event.delta
    if getattr(delta, "type", None) != "input_json_delta":
        return None
    return safe_int(event.index), str(delta.partial_json)


def _translate_sdk_delta(event: Any) -> ModelStreamEvent | None:
    """Convert an Anthropic ``content_block_delta`` event into a ModelStreamEvent."""
    if getattr(event, "type", None) != "content_block_delta":
        return None
    delta = event.delta
    if delta.type == "text_delta":
        return ModelStreamEvent(type="text_delta", text=delta.text)
    if delta.type == "thinking_delta":
        return ModelStreamEvent(type="thinking_delta", text=delta.thinking)
    return None


class AnthropicProvider:
    """Anthropic-compatible streaming model provider.

    Auth and endpoint come from the caller (the registry resolves settings.json);
    the adapter itself only takes the resolved values. An empty ``base_url`` falls
    back to the DeepSeek Anthropic-compatible endpoint.
    """

    constraints = ProtocolConstraints(
        provider="anthropic",
        replay_thinking="same_model",
    )

    def __init__(
        self,
        model: str = "deepseek-flash",
        max_tokens: int = 4096,
        base_url: str | None = None,
        thinking_budget: int | None = 1024,
        api_key: str = "",
    ) -> None:
        if not api_key:
            raise RuntimeError(
                "AnthropicProvider requires an api_key; resolve one via the registry."
            )

        self.model = model
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.base_url = base_url or "https://api.deepseek.com/anthropic"
        self.client = AsyncAnthropic(
            api_key=api_key,
            base_url=self.base_url,
            timeout=httpx.Timeout(
                connect=_REQUEST_CONNECT_TIMEOUT_S,
                read=_REQUEST_READ_TIMEOUT_S,
                write=_REQUEST_CONNECT_TIMEOUT_S,
                pool=_REQUEST_CONNECT_TIMEOUT_S,
            ),
            max_retries=_REQUEST_MAX_RETRIES,
        )

    def _build_request_kwargs(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
    ) -> dict[str, Any]:
        """Assemble keyword arguments for ``client.messages.stream``."""
        system_parts: list[str] = [system] if system else []
        wire_messages: list[dict[str, Any]] = []
        for message in messages:
            role = message.get("role")
            if role == "system":
                sys_text = text_from_message(message)
                if sys_text:
                    system_parts.append(sys_text)
                continue
            if role in ("tool_result", "toolResult"):
                call_id = str(
                    message.get("tool_call_id")
                    or message.get("tool_use_id")
                    or message.get("toolCallId")
                    or ""
                )
                block = make_tool_result_block(
                    call_id,
                    tool_result_text(message),
                    is_error=bool(message.get("is_error", False)),
                )
                if (
                    wire_messages
                    and wire_messages[-1].get("role") == "user"
                    and isinstance(wire_messages[-1].get("content"), list)
                    and all(
                        isinstance(b, dict) and b.get("type") == "tool_result"
                        for b in wire_messages[-1]["content"]
                    )
                ):
                    wire_messages[-1]["content"].append(block)
                else:
                    wire_messages.append({"role": "user", "content": [block]})
                continue
            wire_messages.append(
                {
                    "role": role,
                    "content": message.get("content", ""),
                }
            )

        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": wire_messages,
        }
        if tools:
            kwargs["tools"] = _to_anthropic_tools(tools)
        combined_system = "\n\n".join(part for part in system_parts if part)
        if combined_system:
            kwargs["system"] = combined_system
        if self.thinking_budget is not None:
            budget = min(self.thinking_budget, self.max_tokens - 1)
            if budget > 0:
                kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return kwargs

    async def complete(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
    ) -> ModelResponse:
        """Run a completion by consuming ``complete_stream``."""
        async for event in self.complete_stream(messages, tools, system):
            if event.type == "completed" and event.response is not None:
                return event.response
        raise RuntimeError("provider stream ended without a completed response")

    async def complete_stream(
        self,
        messages: Sequence[Mapping[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> AsyncIterator[ModelStreamEvent]:
        """Stream deltas on the running event loop, aborting within one poll interval.

        The SDK's stream wraps an async generator, so a pending ``__anext__`` must never
        be cancelled just to check the abort flag: cancelling it closes the generator and
        truncates the response mid-sentence. Instead one read task stays in flight across
        polls; only a real abort cancels it.
        """
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        kwargs = self._build_request_kwargs(messages, tools, system)
        raw_tool_inputs: dict[int, str] = {}
        try:
            async with self.client.messages.stream(**kwargs) as stream:
                pending: asyncio.Future[Any] | None = asyncio.ensure_future(
                    stream.__anext__()
                )
                try:
                    while True:
                        if pending is None:
                            break
                        if signal is not None and signal.is_set():
                            pending.cancel()
                            raise ModelRequestAborted()
                        done, _ = await asyncio.wait({pending}, timeout=_ABORT_POLL_S)
                        if not done:
                            continue
                        try:
                            event = pending.result()
                        except StopAsyncIteration:
                            pending = None
                            break
                        pending = asyncio.ensure_future(stream.__anext__())

                        delta = _input_json_delta(event)
                        if delta is not None:
                            index, partial_json = delta
                            raw_tool_inputs[index] = raw_tool_inputs.get(index, "") + partial_json

                        stream_event = _translate_sdk_delta(event)
                        if stream_event is not None:
                            yield stream_event
                finally:
                    if pending is not None:
                        if not pending.done():
                            pending.cancel()
                        with contextlib.suppress(BaseException):
                            await pending

                if signal is not None and signal.is_set():
                    raise ModelRequestAborted()

                yield ModelStreamEvent(
                    type="completed",
                    response=_to_model_response(
                        await stream.get_final_message(), raw_tool_inputs
                    ),
                )
        except (ModelRequestAborted, asyncio.CancelledError):
            raise
        except Exception:
            if signal is not None and signal.is_set():
                raise ModelRequestAborted() from None
            raise
