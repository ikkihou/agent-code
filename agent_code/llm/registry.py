"""Provider registry: a configured ProviderConfig -> ModelProvider.

One factory per protocol; each binds an adapter to an endpoint, resolved auth,
and the model selection. There are no built-in providers: everything comes from
``~/.config/agent-code/settings.json``, so ``/models`` lists exactly what the
user declared.
"""

from __future__ import annotations

from collections.abc import Callable

from .base import ModelProvider
from .config import ProviderConfig, resolve_api_key
from .mock import MockProvider
from .protocols.anthropic_messages import AnthropicProvider
from .protocols.google_genai import GoogleGenAIProvider
from .protocols.openai_completions import OpenAICompletionsProvider
from .protocols.openai_responses import OpenAIResponsesProvider


class ProviderBuildError(RuntimeError):
    """Raised when a provider cannot be constructed (missing key, unknown protocol)."""


def _selected_model(config: ProviderConfig, fallback: str) -> str:
    return config.default_model or (config.models[0] if config.models else fallback)


def build_anthropic(config: ProviderConfig) -> AnthropicProvider:
    """Build the Anthropic Messages provider from resolved configuration."""
    api_key = resolve_api_key(config)
    if not api_key:
        raise ProviderBuildError(
            f"provider '{config.name}' has no API key. Set 'api_key' or 'api_key_env' "
            "(or add the variable to settings.json's env block)."
        )
    return AnthropicProvider(
        model=_selected_model(config, "deepseek-flash"),
        base_url=config.base_url or None,
        max_tokens=config.max_output_tokens,
        api_key=api_key,
    )


def _build_openai_completions(config: ProviderConfig) -> OpenAICompletionsProvider:
    """Build a Chat Completions provider (OpenAI, DeepSeek, or any compatible endpoint)."""
    api_key = resolve_api_key(config) or "none"
    return OpenAICompletionsProvider(
        model=_selected_model(config, "gpt-4.1"),
        api_key=api_key,
        base_url=config.base_url or "https://api.openai.com/v1",
        max_tokens=config.max_output_tokens,
    )


def _build_openai_responses(config: ProviderConfig) -> OpenAIResponsesProvider:
    """Build a Responses API provider (stateless mode)."""
    api_key = resolve_api_key(config)
    if not api_key:
        raise ProviderBuildError(
            f"provider '{config.name}' has no API key. Set 'api_key' or 'api_key_env'."
        )
    return OpenAIResponsesProvider(
        model=_selected_model(config, "gpt-4.1"),
        api_key=api_key,
        base_url=config.base_url or "https://api.openai.com/v1",
        max_output_tokens=config.max_output_tokens,
    )


def _build_google(config: ProviderConfig) -> GoogleGenAIProvider:
    """Build the Gemini provider (AI Studio auth via API key)."""
    api_key = resolve_api_key(config)
    if not api_key:
        raise ProviderBuildError(
            f"provider '{config.name}' has no API key. Set 'api_key' or 'api_key_env'."
        )
    return GoogleGenAIProvider(
        model=_selected_model(config, "gemini-2.0-flash"),
        api_key=api_key,
        base_url=config.base_url or "https://generativelanguage.googleapis.com/v1beta",
        max_output_tokens=config.max_output_tokens,
    )


_FACTORIES: dict[str, Callable[[ProviderConfig], ModelProvider]] = {
    "anthropic-messages": build_anthropic,
    "openai-completions": _build_openai_completions,
    "openai-responses": _build_openai_responses,
    "google-genai": _build_google,
}


def known_protocols() -> set[str]:
    """Return the protocol names the registry can build."""
    return set(_FACTORIES) | {"mock"}


def create_provider_from_config(config: ProviderConfig) -> ModelProvider:
    """Instantiate a ModelProvider from one configured ProviderConfig."""
    if config.protocol == "mock":
        return MockProvider()
    factory = _FACTORIES.get(config.protocol)
    if factory is None:
        raise ProviderBuildError(f"unknown protocol: {config.protocol}")
    return factory(config)
