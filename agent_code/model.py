"""Model provider abstraction, Anthropic streaming adapter, and mock provider."""

from __future__ import annotations

import json
import os
import queue
import threading
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

from anthropic import Anthropic

from .context import TokenUsage, estimate_messages_tokens


@dataclass
class ToolCall:
    """Single tool invocation requested by the model."""

    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class ToolResult:
    """Observation returned from executing a tool call."""

    tool_call_id: str
    content: str
    is_error: bool = False


@dataclass
class ModelResponse:
    """Normalized model completion with optional tool calls and token usage."""

    text: str | None = None
    tool_calls: list[ToolCall] | None = None
    assistant_content: list[dict[str, Any]] | None = None
    stop_reason: str = "end_turn"
    usage: TokenUsage | None = None


class CancellationSignal(Protocol):
    """Cancellation contract satisfied by ``threading.Event``."""

    def is_set(self) -> bool: ...

    def wait(self, timeout: float | None = None) -> bool: ...


class ModelRequestAborted(RuntimeError):
    """Raised when an in-flight model request is cancelled by the user."""


@dataclass(frozen=True)
class ModelStreamEvent:
    """Incremental event yielded by a streaming model completion."""

    type: Literal["text_delta", "thinking_delta", "completed"]
    text: str | None = None
    response: ModelResponse | None = None


class ModelProvider(Protocol):
    """Streaming completion interface consumed by the agent loop."""

    def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> Iterator[ModelStreamEvent]: ...


def _load_claude_settings() -> dict[str, str]:
    """Read environment variables from the ``env`` block of ``~/.claude/settings.json``."""
    settings_path = Path.home() / ".claude" / "settings.json"
    try:
        data = json.loads(settings_path.read_text(encoding="utf-8", errors="replace"))
        return data.get("env", {})
    except FileNotFoundError, json.JSONDecodeError, PermissionError, UnicodeError:
        return {}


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


def _parse_tool_input(value: object) -> dict[str, Any]:
    """Normalize a tool input payload to a dictionary."""
    return value if isinstance(value, dict) else {}


def _content_block_to_dict(block: Any) -> dict[str, Any]:
    """Convert an SDK content block object into a plain dictionary."""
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
        input_tokens=int(input_tokens or 0),
        cache_read_tokens=int(cache_read_tokens or 0),
        output_tokens=int(output_tokens or 0),
    )


def _to_model_response(response: Any) -> ModelResponse:
    """Convert an Anthropic API message into a normalized ModelResponse."""
    text_parts: list[str] = []
    tool_calls: list[ToolCall] = []
    assistant_content: list[dict[str, Any]] = []

    for block in response.content:
        assistant_content.append(_content_block_to_dict(block))
        if block.type == "text":
            text_parts.append(block.text)
        elif block.type == "tool_use":
            tool_calls.append(
                ToolCall(
                    id=block.id,
                    name=block.name,
                    arguments=_parse_tool_input(block.input),
                )
            )

    return ModelResponse(
        text="\n".join(text_parts) or None,
        tool_calls=tool_calls or None,
        assistant_content=assistant_content,
        stop_reason=response.stop_reason or "end_turn",
        usage=_to_token_usage(response),
    )


def _completed_response(events: Iterator[ModelStreamEvent]) -> ModelResponse:
    """Consume a stream and return its final completed ModelResponse."""
    for event in events:
        if event.type == "completed" and event.response is not None:
            return event.response
    raise RuntimeError("provider stream ended without a completed response")


def _start_stream_reader(
    stream: Any,
) -> tuple[queue.Queue[tuple[str, Any]], threading.Thread]:
    """Spawn a daemon thread that reads SDK stream events into a pollable queue."""
    events: queue.Queue[tuple[str, Any]] = queue.Queue()

    def read_stream() -> None:
        try:
            for event in stream:
                events.put(("event", event))
        except Exception as exc:
            events.put(("error", exc))
        finally:
            events.put(("done", None))

    reader = threading.Thread(target=read_stream, name="model-stream-reader", daemon=True)
    reader.start()
    return events, reader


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


class MockProvider:
    """Deterministic in-memory model provider for local testing."""

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
    ) -> ModelResponse:
        """Return a synchronous completion from the mock stream."""
        return _completed_response(self.complete_stream(messages, tools, system))

    def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> Iterator[ModelStreamEvent]:
        """Yield a canned text delta and completed response with deterministic token usage."""
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        usage = TokenUsage(input_tokens=estimate_messages_tokens(messages) + 50)
        response = ModelResponse(text="I am MockProvider; you said: mocking", usage=usage)
        yield ModelStreamEvent(type="text_delta", text=response.text)

        if signal is not None and signal.is_set():
            raise ModelRequestAborted()
        yield ModelStreamEvent(type="completed", response=response)


class AnthropicProvider:
    """Anthropic-compatible streaming model provider (targets DeepSeek by default)."""

    def __init__(
        self,
        model: str = "deepseek-flash",
        max_tokens: int = 4096,
        base_url: str | None = None,
        thinking_budget: int | None = 1024,
    ) -> None:
        claude_env = _load_claude_settings()
        api_key = (
            claude_env.get("ANTHROPIC_AUTH_TOKEN")
            or claude_env.get("ANTHROPIC_API_KEY")
            or os.environ.get("ANTHROPIC_AUTH_TOKEN")
            or os.environ.get("ANTHROPIC_API_KEY")
        )
        if not api_key:
            raise RuntimeError(
                "ANTHROPIC_AUTH_TOKEN is not set. Set it first, e.g. "
                "export ANTHROPIC_AUTH_TOKEN='sk-...'"
            )

        self.model = model
        self.max_tokens = max_tokens
        self.thinking_budget = thinking_budget
        self.base_url = (
            base_url
            or claude_env.get("ANTHROPIC_BASE_URL")
            or os.environ.get("ANTHROPIC_BASE_URL")
            or "https://api.deepseek.com/anthropic"
        )
        self.client = Anthropic(api_key=api_key, base_url=self.base_url)

    def _build_request_kwargs(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
    ) -> dict[str, Any]:
        """Assemble keyword arguments for ``client.messages.stream``."""
        kwargs: dict[str, Any] = {
            "model": self.model,
            "max_tokens": self.max_tokens,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = _to_anthropic_tools(tools)
        if system:
            kwargs["system"] = system
        if self.thinking_budget is not None:
            budget = min(self.thinking_budget, self.max_tokens - 1)
            if budget > 0:
                kwargs["thinking"] = {"type": "enabled", "budget_tokens": budget}
        return kwargs

    def complete(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
    ) -> ModelResponse:
        """Run a blocking completion by consuming ``complete_stream``."""
        return _completed_response(self.complete_stream(messages, tools, system))

    def complete_stream(
        self,
        messages: list[dict[str, Any]],
        tools: list[Any] | None = None,
        system: str | None = None,
        *,
        signal: CancellationSignal | None = None,
    ) -> Iterator[ModelStreamEvent]:
        """Stream deltas on a background reader thread so abort signals interrupt stalled reads."""
        if signal is not None and signal.is_set():
            raise ModelRequestAborted()

        kwargs = self._build_request_kwargs(messages, tools, system)
        with self.client.messages.stream(**kwargs) as stream:
            events, reader = _start_stream_reader(stream)
            try:
                while True:
                    if signal is not None and signal.is_set():
                        raise ModelRequestAborted()
                    try:
                        kind, payload = events.get(timeout=0.05)
                    except queue.Empty:
                        continue

                    if kind == "done":
                        break
                    if kind == "error":
                        if signal is not None and signal.is_set():
                            raise ModelRequestAborted() from None
                        raise payload

                    stream_event = _translate_sdk_delta(payload)
                    if stream_event is not None:
                        yield stream_event

                if signal is not None and signal.is_set():
                    raise ModelRequestAborted()

                yield ModelStreamEvent(
                    type="completed",
                    response=_to_model_response(stream.get_final_message()),
                )
            except ModelRequestAborted:
                raise
            except Exception:
                if signal is not None and signal.is_set():
                    raise ModelRequestAborted() from None
                raise
            finally:
                stream.close()
                reader.join(timeout=0.1)


def create_provider(
    name: str,
    model: str,
    base_url: str | None = None,
) -> ModelProvider:
    """Instantiate a ModelProvider by name (``anthropic`` or ``mock``)."""
    if name == "anthropic":
        return AnthropicProvider(model=model, base_url=base_url)
    if name == "mock":
        return MockProvider()
    raise ValueError(f"unknown provider: {name}")
