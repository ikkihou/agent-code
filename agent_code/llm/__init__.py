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
    Settings,
    default_config_path,
    get_provider,
    load_settings,
    reset_settings_cache,
    resolve_api_key,
    settings_env_value,
)
from .mock import MockProvider
from .protocols.anthropic_messages import (
    AnthropicProvider,
    _content_block_to_dict,
    _to_model_response,
    _translate_sdk_delta,
)
from .types import (
    AgentMessage,
    AssistantMessage,
    CustomMessage,
    Message,
    SystemMessage,
    ToolCall,
    ToolResultMessage,
    UserMessage,
    assistant_message,
    convert_to_llm,
    custom_message,
    default_convert_to_llm,
    system_message,
    tool_result_message,
    user_message,
)

__all__ = [
    "AgentMessage",
    "AssistantMessage",
    "CustomMessage",
    "Message",
    "SystemMessage",
    "ToolCall",
    "ToolResultMessage",
    "UserMessage",
    "assistant_message",
    "convert_to_llm",
    "custom_message",
    "default_convert_to_llm",
    "system_message",
    "tool_result_message",
    "user_message",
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
    "Settings",
    "default_config_path",
    "get_provider",
    "load_settings",
    "reset_settings_cache",
    "resolve_api_key",
    "settings_env_value",
    "_ABORT_POLL_S",
    "_to_model_response",
    "_content_block_to_dict",
    "_translate_sdk_delta",
]


def create_provider(
    name: str,
    model: str | None = None,
    base_url: str | None = None,
) -> ModelProvider:
    """Instantiate a ModelProvider for a provider declared in the settings file.

    ``name`` must be a key under ``providers`` in ``~/.config/agent-code/settings.json``
    (or ``mock`` for tests); anything else is rejected. ``model`` selects a model from
    that provider's catalog; ``base_url`` overrides the configured endpoint.
    """
    if name == "mock":
        return MockProvider()
    from .registry import ProviderBuildError, create_provider_from_config

    config = get_provider(name)
    if config is None:
        raise ValueError(
            f"unknown provider: {name} (declare it under 'providers' in "
            f"{default_config_path()})"
        )
    config = _with_overrides(config, model, base_url)
    try:
        return create_provider_from_config(config)
    except ProviderBuildError as exc:
        raise RuntimeError(str(exc)) from None


def _with_overrides(
    config: ProviderConfig,
    model: str | None,
    base_url: str | None,
) -> ProviderConfig:
    """Apply per-call model and endpoint overrides to a configured provider."""
    from dataclasses import replace

    merged = replace(config)
    if model:
        merged.default_model = model
    if base_url:
        merged.base_url = base_url
    return merged
