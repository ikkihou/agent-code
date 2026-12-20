"""Multi-LLM layer: canonical message format, transforms, protocol adapters, and providers.

This package root doubles as the public facade over the provider seam: imports
like ``from agent_code.llm import ModelResponse, create_provider`` resolve here,
and every symbol re-exported below is the same object the submodules define.
"""

from __future__ import annotations

from .base import (
    ABORT_POLL_S,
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
from .protocols.anthropic_messages import AnthropicProvider
from .transform import (
    ANTHROPIC_CONSTRAINTS,
    ProtocolConstraints,
    transform_messages,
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
    calls_from_blocks,
    content_blocks,
    convert_to_llm,
    custom_message,
    make_text_block,
    make_tool_result_block,
    make_tool_use_block,
    message_provenance,
    set_provenance,
    system_message,
    text_from_message,
    tool_result_blocks,
    tool_result_ids,
    tool_result_message,
    tool_result_text,
    tool_use_blocks,
    tool_use_ids,
    user_message,
)
from .usage import (
    TokenUsage,
    estimate_message_tokens,
    estimate_messages_tokens,
    estimate_tokens,
)
from .validation import (
    ToolArgumentError,
    coerce_tool_arguments,
    parse_tool_arguments,
    validate_tool_arguments,
)

__all__ = [
    "ABORT_POLL_S",
    "ANTHROPIC_CONSTRAINTS",
    "AgentMessage",
    "AnthropicProvider",
    "AssistantMessage",
    "CancellationSignal",
    "CustomMessage",
    "Message",
    "MockProvider",
    "ModelProvider",
    "ModelRequestAborted",
    "ModelResponse",
    "ModelStreamEvent",
    "ProtocolConstraints",
    "ProviderConfig",
    "Settings",
    "SystemMessage",
    "TokenUsage",
    "ToolArgumentError",
    "ToolCall",
    "ToolResult",
    "ToolResultMessage",
    "UserMessage",
    "assistant_message",
    "calls_from_blocks",
    "coerce_tool_arguments",
    "content_blocks",
    "convert_to_llm",
    "create_provider",
    "custom_message",
    "default_config_path",
    "estimate_message_tokens",
    "estimate_messages_tokens",
    "estimate_tokens",
    "get_provider",
    "load_settings",
    "make_text_block",
    "make_tool_result_block",
    "make_tool_use_block",
    "message_provenance",
    "parse_tool_arguments",
    "reset_settings_cache",
    "resolve_api_key",
    "set_provenance",
    "settings_env_value",
    "system_message",
    "text_from_message",
    "tool_result_blocks",
    "tool_result_ids",
    "tool_result_message",
    "tool_result_text",
    "tool_use_blocks",
    "tool_use_ids",
    "transform_messages",
    "user_message",
    "validate_tool_arguments",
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
