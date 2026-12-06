"""Vendor factories and the provider registry: configuration -> ModelProvider.

One factory per vendor; each binds a protocol adapter to an endpoint, auth chain,
and model catalog. DeepSeek speaks the OpenAI Completions protocol natively, so it
reuses that adapter with a different base_url — no new protocol code.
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


def build_anthropic(config: ProviderConfig) -> AnthropicProvider:
    """Build the Anthropic Messages provider from resolved configuration."""
    api_key = resolve_api_key(config)
    if not api_key:
        raise ProviderBuildError(
            "anthropic API key not found. Set ANTHROPIC_AUTH_TOKEN or ANTHROPIC_API_KEY."
        )
    return AnthropicProvider(
        model=config.default_model or (config.models[0] if config.models else "deepseek-flash"),
        base_url=config.base_url or None,
        max_tokens=config.max_output_tokens,
    )


def _build_openai_completions(config: ProviderConfig) -> OpenAICompletionsProvider:
    """Build a Chat Completions provider (OpenAI, DeepSeek, or any compatible endpoint)."""
    api_key = resolve_api_key(config) or "none"
    return OpenAICompletionsProvider(
        model=config.default_model or (config.models[0] if config.models else "gpt-4.1"),
        api_key=api_key,
        base_url=config.base_url or "https://api.openai.com/v1",
        max_tokens=config.max_output_tokens,
    )


def _build_openai_responses(config: ProviderConfig) -> OpenAIResponsesProvider:
    """Build a Responses API provider (stateless mode)."""
    api_key = resolve_api_key(config)
    if not api_key:
        raise ProviderBuildError("openai API key not found. Set OPENAI_API_KEY.")
    return OpenAIResponsesProvider(
        model=config.default_model or (config.models[0] if config.models else "gpt-4.1"),
        api_key=api_key,
        base_url=config.base_url or "https://api.openai.com/v1",
        max_output_tokens=config.max_output_tokens,
    )


def _build_google(config: ProviderConfig) -> GoogleGenAIProvider:
    """Build the Gemini provider (AI Studio auth via API key)."""
    api_key = resolve_api_key(config)
    if not api_key:
        raise ProviderBuildError("google API key not found. Set GEMINI_API_KEY.")
    return GoogleGenAIProvider(
        model=config.default_model or (config.models[0] if config.models else "gemini-2.0-flash"),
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

# Built-in provider table: sensible defaults; user config overrides per field.
BUILTIN_PROVIDER_CONFIGS: dict[str, ProviderConfig] = {
    "anthropic": ProviderConfig(
        name="anthropic",
        protocol="anthropic-messages",
        base_url="",
        api_key_env="ANTHROPIC_AUTH_TOKEN",
        models=["claude-sonnet-4-5"],
        default_model=None,
        context_window=131072,
    ),
    "openai": ProviderConfig(
        name="openai",
        protocol="openai-completions",
        base_url="https://api.openai.com/v1",
        api_key_env="OPENAI_API_KEY",
        models=["gpt-4.1"],
        default_model=None,
        context_window=131072,
    ),
    "google": ProviderConfig(
        name="google",
        protocol="google-genai",
        base_url="https://generativelanguage.googleapis.com/v1beta",
        api_key_env="GEMINI_API_KEY",
        models=["gemini-2.0-flash"],
        default_model=None,
        context_window=131072,
    ),
    "deepseek": ProviderConfig(
        name="deepseek",
        protocol="openai-completions",
        base_url="https://api.deepseek.com/v1",
        api_key_env="DEEPSEEK_API_KEY",
        models=["deepseek-chat", "deepseek-reasoner"],
        default_model="deepseek-chat",
        context_window=131072,
    ),
    "mock": ProviderConfig(
        name="mock",
        protocol="mock",
        base_url="",
        models=["mock-1"],
        default_model="mock-1",
        context_window=8192,
    ),
}


def known_protocols() -> set[str]:
    """Return the protocol names the registry can build."""
    return set(_FACTORIES) | {"mock"}


def create_provider_from_config(config: ProviderConfig) -> ModelProvider:
    """Instantiate a ModelProvider from one resolved ProviderConfig."""
    if config.protocol == "mock":
        return MockProvider()
    factory = _FACTORIES.get(config.protocol)
    if factory is None:
        raise ProviderBuildError(f"unknown protocol: {config.protocol}")
    return factory(config)
