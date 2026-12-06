"""User-level LLM configuration: ``~/.config/agent-code/llm.json``.

Each entry under ``providers`` names one provider (a vendor endpoint + model
catalog + protocol binding). Built-in defaults for known vendors come from the
registry; user entries override or extend them, and custom entries (any
base_url + protocol + models list) make arbitrary OpenAI-compatible endpoints
usable. The ``protocol`` field is explicit so name->protocol is never inferred.

Auth resolution order: ``api_key`` (plaintext) -> ``api_key_env`` variable ->
vendor default env name. Plaintext keys belong in a 0600 file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

CONFIG_DIR_NAME = "agent-code"
CONFIG_FILE_NAME = "llm.json"


@dataclass
class ProviderConfig:
    """Resolved configuration for one provider entry."""

    name: str
    protocol: str
    base_url: str
    api_key: str | None = None
    api_key_env: str | None = None
    models: list[str] = field(default_factory=list)
    default_model: str | None = None
    context_window: int | None = None
    max_output_tokens: int = 4096


def default_config_path(home: Path | None = None) -> Path:
    """Return the platform config path for ``llm.json``."""
    if home is None:
        home = Path.home()
    return home / ".config" / CONFIG_DIR_NAME / CONFIG_FILE_NAME


def _parse_provider(name: str, raw: dict[str, Any], defaults: ProviderConfig) -> ProviderConfig:
    """Merge one user entry over the built-in defaults for that provider."""
    return ProviderConfig(
        name=name,
        protocol=str(raw.get("protocol", defaults.protocol)),
        base_url=str(raw.get("base_url", defaults.base_url)),
        api_key=raw.get("api_key"),
        api_key_env=raw.get("api_key_env", defaults.api_key_env),
        models=[str(m) for m in raw.get("models", defaults.models)],
        default_model=raw.get("default_model", defaults.default_model),
        context_window=raw.get("context_window", defaults.context_window),
        max_output_tokens=int(raw.get("max_output_tokens", defaults.max_output_tokens)),
    )


def load_config(
    path: Path | None = None,
    builtin: dict[str, ProviderConfig] | None = None,
) -> dict[str, ProviderConfig]:
    """Load ``llm.json`` and merge user entries over built-in provider defaults.

    Unknown providers (custom entries) become new ProviderConfig entries. A missing
    or malformed file leaves the built-in table untouched.
    """
    merged = {name: _clone(cfg) for name, cfg in (builtin or {}).items()}
    if path is None:
        path = default_config_path()
    try:
        data = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (FileNotFoundError, json.JSONDecodeError, PermissionError, UnicodeError, OSError):
        return merged
    if not isinstance(data, dict):
        return merged

    raw_providers = data.get("providers")
    if not isinstance(raw_providers, dict):
        return merged

    for name, raw in raw_providers.items():
        if not isinstance(raw, dict):
            continue
        base = merged.get(name)
        if base is not None:
            merged[name] = _parse_provider(name, raw, base)
        else:
            protocol = str(raw.get("protocol", "openai-completions"))
            merged[name] = ProviderConfig(
                name=name,
                protocol=protocol,
                base_url=str(raw.get("base_url", "")),
                api_key=raw.get("api_key"),
                api_key_env=raw.get("api_key_env"),
                models=[str(m) for m in raw.get("models", [])],
                default_model=raw.get("default_model"),
                context_window=raw.get("context_window"),
                max_output_tokens=int(raw.get("max_output_tokens", 4096)),
            )
    return merged


def _claude_settings_env() -> dict[str, str]:
    """Read the ``env`` block of ``~/.claude/settings.json``.

    The agent CLI is often launched without those variables exported, but the
    user's token lives there; it participates in auth resolution below.
    """
    try:
        data = json.loads(
            (Path.home() / ".claude" / "settings.json").read_text(
                encoding="utf-8", errors="replace"
            )
        )
        env = data.get("env", {})
        return env if isinstance(env, dict) else {}
    except (FileNotFoundError, json.JSONDecodeError, PermissionError, UnicodeError, OSError):
        return {}


def resolve_api_key(config: ProviderConfig) -> str | None:
    """Resolve the API key: plaintext -> named env var -> vendor default env var.

    Environment lookup covers both the process environment and the ``env`` block
    of ``~/.claude/settings.json`` (settings win only where the process has no
    value, mirroring shell-export semantics).
    """
    if config.api_key:
        return config.api_key
    settings_env = _claude_settings_env()
    env_chain: list[str | None] = [config.api_key_env]
    if config.name == "anthropic":
        env_chain += ["ANTHROPIC_AUTH_TOKEN", "ANTHROPIC_API_KEY"]
    elif config.name == "openai":
        env_chain += ["OPENAI_API_KEY"]
    elif config.name == "google":
        env_chain += ["GEMINI_API_KEY", "GOOGLE_API_KEY"]
    elif config.name == "deepseek":
        env_chain += ["DEEPSEEK_API_KEY"]
    for var in env_chain:
        if not var:
            continue
        value = os.environ.get(var) or settings_env.get(var)
        if value:
            return str(value)
    return None


def _clone(cfg: ProviderConfig) -> ProviderConfig:
    return ProviderConfig(
        name=cfg.name,
        protocol=cfg.protocol,
        base_url=cfg.base_url,
        api_key=cfg.api_key,
        api_key_env=cfg.api_key_env,
        models=list(cfg.models),
        default_model=cfg.default_model,
        context_window=cfg.context_window,
        max_output_tokens=cfg.max_output_tokens,
    )
