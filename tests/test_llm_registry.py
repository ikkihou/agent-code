"""Config loading, auth resolution, and registry construction tests."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from agent_code.llm.config import (
    ProviderConfig,
    default_config_path,
    load_config,
    resolve_api_key,
)
from agent_code.llm.registry import (
    BUILTIN_PROVIDER_CONFIGS,
    ProviderBuildError,
    create_provider_from_config,
    known_protocols,
)


def _write(tmp_path: Path, data: dict) -> Path:
    path = tmp_path / "llm.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


class TestLoadConfig:
    def test_missing_file_returns_builtins(self, tmp_path: Path) -> None:
        configs = load_config(path=tmp_path / "nope.json", builtin=BUILTIN_PROVIDER_CONFIGS)
        assert set(configs) == set(BUILTIN_PROVIDER_CONFIGS)

    def test_user_entry_overrides_single_field(self, tmp_path: Path) -> None:
        path = _write(tmp_path, {"providers": {"deepseek": {"default_model": "deepseek-reasoner"}}})
        configs = load_config(path=path, builtin=BUILTIN_PROVIDER_CONFIGS)
        assert configs["deepseek"].default_model == "deepseek-reasoner"
        assert configs["deepseek"].protocol == "openai-completions"  # builtin preserved

    def test_custom_entry_creates_provider(self, tmp_path: Path) -> None:
        path = _write(
            tmp_path,
            {
                "providers": {
                    "local-vllm": {
                        "protocol": "openai-completions",
                        "base_url": "http://localhost:8000/v1",
                        "api_key": "none",
                        "models": ["Qwen3-32B"],
                    }
                }
            },
        )
        configs = load_config(path=path, builtin=BUILTIN_PROVIDER_CONFIGS)
        assert configs["local-vllm"].base_url == "http://localhost:8000/v1"
        assert configs["local-vllm"].protocol == "openai-completions"

    def test_protocol_is_explicit(self, tmp_path: Path) -> None:
        path = _write(tmp_path, {"providers": {"openai": {"protocol": "openai-responses"}}})
        configs = load_config(path=path, builtin=BUILTIN_PROVIDER_CONFIGS)
        assert configs["openai"].protocol == "openai-responses"

    def test_malformed_file_is_ignored(self, tmp_path: Path) -> None:
        path = tmp_path / "llm.json"
        path.write_text("{not json", encoding="utf-8")
        configs = load_config(path=path, builtin=BUILTIN_PROVIDER_CONFIGS)
        assert set(configs) == set(BUILTIN_PROVIDER_CONFIGS)

    def test_context_window_override(self, tmp_path: Path) -> None:
        path = _write(tmp_path, {"providers": {"mock": {"context_window": 40000}}})
        configs = load_config(path=path, builtin=BUILTIN_PROVIDER_CONFIGS)
        assert configs["mock"].context_window == 40000


class TestAuthResolution:
    def test_plaintext_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "from-env")
        cfg = ProviderConfig(
            name="deepseek", protocol="openai-completions", base_url="", api_key="plain"
        )
        assert resolve_api_key(cfg) == "plain"

    def test_env_chain_vendor_default(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("DEEPSEEK_API_KEY", "sk-ds")
        cfg = ProviderConfig(name="deepseek", protocol="openai-completions", base_url="")
        assert resolve_api_key(cfg) == "sk-ds"

    def test_env_chain_named_var(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        monkeypatch.setenv("MY_KEY", "sk-custom")
        cfg = ProviderConfig(
            name="deepseek", protocol="openai-completions", base_url="", api_key_env="MY_KEY"
        )
        assert resolve_api_key(cfg) == "sk-custom"

    def test_missing_everything_returns_none(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
        cfg = ProviderConfig(name="deepseek", protocol="openai-completions", base_url="")
        assert resolve_api_key(cfg) is None

    def test_claude_settings_env_fallback(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        """``~/.claude/settings.json``'s env block supplies the key when the shell has none.

        The CLI is often launched without exported variables; the token lives in
        Claude's settings and must still resolve (regression: startup failed with
        "anthropic API key not found").
        """
        settings_dir = tmp_path / ".claude"
        settings_dir.mkdir()
        (settings_dir / "settings.json").write_text(
            json.dumps({"env": {"ANTHROPIC_AUTH_TOKEN": "sk-from-settings"}}),
            encoding="utf-8",
        )
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        cfg = ProviderConfig(
            name="anthropic", protocol="anthropic-messages", base_url=""
        )
        assert resolve_api_key(cfg) == "sk-from-settings"

    def test_process_env_beats_settings_env(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))
        monkeypatch.setenv("ANTHROPIC_AUTH_TOKEN", "sk-from-shell")
        cfg = ProviderConfig(
            name="anthropic", protocol="anthropic-messages", base_url=""
        )
        assert resolve_api_key(cfg) == "sk-from-shell"


class TestRegistry:
    def test_mock_builds(self) -> None:
        cfg = BUILTIN_PROVIDER_CONFIGS["mock"]
        provider = create_provider_from_config(cfg)
        assert provider is not None

    def test_unknown_protocol_raises(self) -> None:
        cfg = ProviderConfig(name="x", protocol="nope", base_url="")
        with pytest.raises(ProviderBuildError):
            create_provider_from_config(cfg)

    def test_deepseek_needs_no_key_for_build_but_defaults_to_none_sentinel(self) -> None:
        """OpenAI-completions providers build without a key (sentinel 'none') for local endpoints."""
        cfg = ProviderConfig(
            name="local",
            protocol="openai-completions",
            base_url="http://localhost:8000/v1",
            api_key="none",
            models=["Qwen3-32B"],
            default_model="Qwen3-32B",
        )
        provider = create_provider_from_config(cfg)
        assert provider is not None

    def test_anthropic_without_key_raises(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        monkeypatch.setenv("HOME", str(tmp_path))  # no ~/.claude/settings.json fallback
        monkeypatch.delenv("ANTHROPIC_AUTH_TOKEN", raising=False)
        monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
        cfg = ProviderConfig(
            name="anthropic",
            protocol="anthropic-messages",
            base_url="https://api.anthropic.com",
            models=["claude-sonnet-4-5"],
        )
        with pytest.raises(ProviderBuildError):
            create_provider_from_config(cfg)

    def test_known_protocols_cover_builtin_table(self) -> None:
        for cfg in BUILTIN_PROVIDER_CONFIGS.values():
            assert cfg.protocol in known_protocols()


def test_default_config_path_is_platform_layout() -> None:
    path = default_config_path(Path("/home/x"))
    assert path == Path("/home/x/.config/agent-code/llm.json")
