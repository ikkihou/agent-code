"""Multi-LLM layer: canonical message format, transforms, protocol adapters, and providers.

This package root doubles as the public facade over the provider seam: imports
like ``from agent_code.llm import ModelResponse, create_provider`` resolve here,
and every symbol re-exported below is the same object the submodules define.
"""

from __future__ import annotations

from .base import (
    _ABORT_POLL_S,
    CancellationSignal,
    ModelProvider,
    ModelRequestAborted,
    ModelResponse,
    ModelStreamEvent,
    ToolResult,
)
from .config import (
    ProviderConfig,
    default_config_path,
    load_config,
    resolve_api_key,
)
from .mock import MockProvider
from .protocols.anthropic_messages import (
    AnthropicProvider,
    _content_block_to_dict,
    _load_claude_settings,
    _to_model_response,
    _translate_sdk_delta,
)
from .types import ToolCall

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
    "ProviderConfig",
    "default_config_path",
    "load_config",
    "resolve_api_key",
    "_ABORT_POLL_S",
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
    """Instantiate a ModelProvider by name via the registry.

    ``name`` is a provider key (``anthropic``, ``openai``, ``google``, ``deepseek``,
    ``mock``, or a custom entry from ``~/.config/agent-code/llm.json``). ``model``
    selects the model; ``base_url`` overrides the configured endpoint.
    """
    if name == "mock":
        return MockProvider()
    from .registry import (
        BUILTIN_PROVIDER_CONFIGS,
        ProviderBuildError,
        create_provider_from_config,
    )

    configs = load_config(builtin=BUILTIN_PROVIDER_CONFIGS)
    config = configs.get(name)
    if config is None:
        raise ValueError(f"unknown provider: {name}")
    if model:
        config.default_model = model
    if base_url:
        config.base_url = base_url
    try:
        return create_provider_from_config(config)
    except ProviderBuildError as exc:
        raise RuntimeError(str(exc)) from None
