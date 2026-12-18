"""agent-code's own configuration: ``~/.config/agent-code/settings.json``.

The file is the single source of truth for providers, models, and environment
variables — nothing is read from other agents' configs, and nothing is loaded
that the file does not declare. Shape:

.. code-block:: json

    {
      "env": {"ANTHROPIC_AUTH_TOKEN": "sk-..."},
      "default_provider": "magpie",
      "providers": {
        "magpie": {
          "protocol": "openai-completions",
          "base_url": "http://127.0.0.1:3425/v1",
          "api_key_env": "ANTHROPIC_AUTH_TOKEN",
          "models": ["workbuddy/auto", "workbuddy/deepseek-v4.1-flash"],
          "default_model": "workbuddy/auto",
          "context_window": 256000
        }
      }
    }

Auth resolution: ``api_key`` (plaintext) -> ``api_key_env`` looked up in the
file's ``env`` block, then the process environment. Plaintext keys belong in a
0600 file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any

CONFIG_DIR_NAME = "agent-code"
CONFIG_FILE_NAME = "settings.json"


@dataclass
class ProviderConfig:
    """One provider entry: vendor endpoint + model catalog + protocol binding."""

    name: str
    protocol: str
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    models: list[str] = field(default_factory=list)
    default_model: str | None = None
    context_window: int | None = None
    max_output_tokens: int = 4096


@dataclass(frozen=True)
class Settings:
    """Parsed settings file: environment variables plus the provider table."""

    env: dict[str, str] = field(default_factory=dict)
    providers: dict[str, ProviderConfig] = field(default_factory=dict)
    default_provider: str | None = None


def default_config_path(home: Path | None = None) -> Path:
    """Return the settings path: ``~/.config/agent-code/settings.json``."""
    if home is None:
        home = Path.home()
    return home / ".config" / CONFIG_DIR_NAME / CONFIG_FILE_NAME


def _parse_provider(name: str, raw: dict[str, Any]) -> ProviderConfig:
    """Build one ProviderConfig from a raw settings entry."""
    raw_models = raw.get("models")
    models = (
        [str(m) for m in raw_models if isinstance(m, (str, int, float))]
        if isinstance(raw_models, list)
        else []
    )
    try:
        max_output_tokens = int(raw.get("max_output_tokens", 4096))
    except (TypeError, ValueError):
        max_output_tokens = 4096
    raw_default_model = raw.get("default_model")
    default_model = (
        raw_default_model
        if isinstance(raw_default_model, str) and raw_default_model
        else (models[0] if models else None)
    )
    raw_context_window = raw.get("context_window")
    context_window: int | None
    if isinstance(raw_context_window, int) and not isinstance(raw_context_window, bool):
        context_window = raw_context_window
    elif isinstance(raw_context_window, str) and raw_context_window.isdigit():
        context_window = int(raw_context_window)
    else:
        context_window = None
    api_key = raw.get("api_key")
    api_key_env = raw.get("api_key_env")
    return ProviderConfig(
        name=name,
        protocol=str(raw.get("protocol", "openai-completions")),
        base_url=str(raw.get("base_url", "")),
        api_key=api_key if isinstance(api_key, str) and api_key else None,
        api_key_env=api_key_env if isinstance(api_key_env, str) and api_key_env else None,
        models=models,
        default_model=default_model,
        context_window=context_window,
        max_output_tokens=max_output_tokens,
    )


@lru_cache(maxsize=None)
def _cached_settings(config_path: str, home: str) -> Settings:
    """Parse and cache settings; cache key covers path and home so tests can redirect."""
    path = Path(config_path)
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError, UnicodeError, OSError):
        return Settings()

    if not isinstance(data, dict):
        return Settings()

    env_raw = data.get("env")
    env = (
        {str(k): str(v) for k, v in env_raw.items() if isinstance(v, (str, int, float, bool))}
        if isinstance(env_raw, dict)
        else {}
    )

    providers: dict[str, ProviderConfig] = {}
    raw_providers = data.get("providers")
    if isinstance(raw_providers, dict):
        for name, raw in raw_providers.items():
            if isinstance(raw, dict):
                providers[str(name)] = _parse_provider(str(name), raw)

    default_provider = data.get("default_provider")
    return Settings(
        env=env,
        providers=providers,
        default_provider=str(default_provider) if isinstance(default_provider, str) else None,
    )


def load_settings(home: Path | None = None) -> Settings:
    """Load and cache ``~/.config/agent-code/settings.json``.

    A missing or malformed file yields empty Settings: providers not declared
    there do not exist. Tests redirect ``home``; the cache keys on both inputs.
    """
    resolved_home = home if home is not None else Path.home()
    return _cached_settings(str(default_config_path(resolved_home)), str(resolved_home))


def reset_settings_cache() -> None:
    """Drop the cached settings (tests, or after the user edits the file mid-run)."""
    _cached_settings.cache_clear()


def get_provider(name: str) -> ProviderConfig | None:
    """Return one configured provider, or None if the settings file does not declare it."""
    return load_settings().providers.get(name)


def resolve_api_key(config: ProviderConfig) -> str | None:
    """Resolve the API key: plaintext -> api_key_env in settings env -> process env."""
    if config.api_key:
        return config.api_key
    if config.api_key_env:
        value = load_settings().env.get(config.api_key_env) or os.environ.get(config.api_key_env)
        if value:
            return str(value)
    return None


def settings_env_value(name: str) -> str | None:
    """Look up one variable from the settings file's ``env`` block only."""
    return load_settings().env.get(name)
