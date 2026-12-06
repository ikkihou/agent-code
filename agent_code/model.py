"""Model provider abstraction — compatibility shell over the :mod:`agent_code.llm` package.

The provider seam lives in ``agent_code/llm/`` (types, transform, protocol adapters,
mock). This module re-exports the public surface so existing imports keep working;
``create_provider`` here remains the single factory entry point until the registry
lands in ``llm/registry.py``.
"""

from __future__ import annotations

from .llm.base import (
    _ABORT_POLL_S,
    CancellationSignal,
    ModelProvider,
    ModelRequestAborted,
    ModelResponse,
    ModelStreamEvent,
    ToolResult,
)
from .llm.mock import MockProvider
from .llm.protocols.anthropic_messages import (
    AnthropicProvider,
    _content_block_to_dict,
    _load_claude_settings,
    _to_model_response,
    _translate_sdk_delta,
)
from .llm.types import ToolCall

__all__ = [
    "ToolCall",
    "ToolResult",
    "ModelResponse",
    "CancellationSignal",
    "ModelRequestAborted",
    "ModelStreamEvent",
    "ModelProvider",
    "MockProvider",
    "AnthropicProvider",
    "create_provider",
    "_to_model_response",
    "_content_block_to_dict",
    "_translate_sdk_delta",
    "_load_claude_settings",
]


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
