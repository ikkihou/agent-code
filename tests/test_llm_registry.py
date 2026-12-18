"""Settings loading, auth resolution, and registry construction tests."""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest

from agent_code.llm.config import (
    ProviderConfig,
    default_config_path,
    get_provider,
    load_settings,
    reset_settings_cache,
    resolve_api_key,
    settings_env_value,
)
from agent_code.llm.registry import (
    ProviderBuildError,
    create_provider_from_config,
    known_protocols,
)


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[Path, None, None]:
    """Point HOME at an empty dir and clear the settings cache for every test."""
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    reset_settings_cache()
    yield tmp_path
    reset_settings_cache()


def _write_settings(home: Path, data: dict) -> Path:
    config_dir = home / ".config" / "agent-code"
    config_dir.mkdir(parents=True, exist_ok=True)
    path = config_dir / "settings.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    reset_settings_cache()
    return path


class TestLoadSettings:
    def test_missing_file_yields_empty_settings(self, tmp_path: Path) -> None:
        settings = load_settings(home=tmp_path)
        assert settings.providers == {}
        assert settings.env == {}
        assert settings.default_provider is None

    def test_malformed_file_yields_empty_settings(self, tmp_path: Path) -> None:
        config_dir = tmp_path / ".config" / "agent-code"
        config_dir.mkdir(parents=True)
        (config_dir / "settings.json").write_text("{not json", encoding="utf-8")
        settings = load_settings(home=tmp_path)
        assert settings.providers == {}

    def test_providers_parse_from_settings(self, tmp_path: Path) -> None:
        _write_settings(
            tmp_path,
            {
                "default_provider": "magpie",
                "providers": {
                    "magpie": {
                        "protocol": "openai-completions",
                        "base_url": "http://127.0.0.1:3425/v1",
                        "api_key_env": "MAGPIE_KEY",
                        "models": ["m1", "m2"],
                        "default_model": "m1",
                        "context_window": 256000,
                    }
                },
            },
        )
        settings = load_settings(home=tmp_path)
        cfg = settings.providers["magpie"]
        assert cfg.protocol == "openai-completions"
        assert cfg.base_url == "http://127.0.0.1:3425/v1"
        assert cfg.models == ["m1", "m2"]
        assert cfg.default_model == "m1"
        assert cfg.context_window == 256000
        assert settings.default_provider == "magpie"

    def test_default_model_defaults_to_first_listed(self, tmp_path: Path) -> None:
        _write_settings(
            tmp_path,
            {"providers": {"p": {"protocol": "openai-completions", "models": ["a", "b"]}}},
        )
        cfg = load_settings(home=tmp_path).providers["p"]
        assert cfg.default_model == "a"

    def test_env_block_parses(self, tmp_path: Path) -> None:
        _write_settings(tmp_path, {"env": {"MY_TOKEN": "sk-test", "BAD": None, "N": 5}})
        settings = load_settings(home=tmp_path)
        assert settings.env["MY_TOKEN"] == "sk-test"
        assert settings.env["N"] == "5"
        assert "BAD" not in settings.env

    def test_undeclared_provider_does_not_exist(self, tmp_path: Path) -> None:
        _write_settings(tmp_path, {"providers": {"only": {"protocol": "mock"}}})
        assert get_provider("anthropic") is None
        assert get_provider("openai") is None
        assert get_provider("only") is not None

    def test_get_provider_reads_cached_settings(self, tmp_path: Path) -> None:
        _write_settings(
            tmp_path, {"providers": {"p": {"protocol": "openai-completions", "models": ["a"]}}}
        )
        provider = get_provider("p")
        assert provider is not None
        assert provider.name == "p"


class TestAuthResolution:
    def test_plaintext_wins(self, tmp_path: Path) -> None:
        _write_settings(tmp_path, {"env": {"K": "from-settings"}})
        cfg = ProviderConfig(name="p", protocol="openai-completions", base_url="", api_key="plain")
        assert resolve_api_key(cfg) == "plain"

    def test_api_key_env_resolves_from_settings_env(self, tmp_path: Path) -> None:
        _write_settings(tmp_path, {"env": {"MAGPIE_KEY": "sk-settings"}})
        cfg = ProviderConfig(
            name="p", protocol="openai-completions", base_url="", api_key_env="MAGPIE_KEY"
        )
        assert resolve_api_key(cfg) == "sk-settings"

    def test_api_key_env_resolves_from_process_env(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("SHELL_KEY", "sk-shell")
        cfg = ProviderConfig(
            name="p", protocol="openai-completions", base_url="", api_key_env="SHELL_KEY"
        )
        assert resolve_api_key(cfg) == "sk-shell"

    def test_settings_env_used_for_any_provider(self, tmp_path: Path) -> None:
        """No vendor-specific fallbacks: the settings file alone decides."""
        cfg = ProviderConfig(name="anthropic", protocol="anthropic-messages", base_url="")
        assert resolve_api_key(cfg) is None

    def test_missing_everything_returns_none(self, tmp_path: Path) -> None:
        cfg = ProviderConfig(
            name="p", protocol="openai-completions", base_url="", api_key_env="NOWHERE"
        )
        assert resolve_api_key(cfg) is None

    def test_settings_env_value_helper(self, tmp_path: Path) -> None:
        _write_settings(tmp_path, {"env": {"X": "1"}})
        assert settings_env_value("X") == "1"
        assert settings_env_value("Y") is None


class TestRegistry:
    def test_mock_builds(self) -> None:
        cfg = ProviderConfig(name="mock", protocol="mock", base_url="", models=["mock-1"])
        provider = create_provider_from_config(cfg)
        assert provider is not None

    def test_unknown_protocol_raises(self) -> None:
        cfg = ProviderConfig(name="x", protocol="nope", base_url="")
        with pytest.raises(ProviderBuildError):
            create_provider_from_config(cfg)

    def test_openai_completions_builds_without_key_for_local_endpoints(self) -> None:
        """Local gateways (magpie, vLLM) may not need a real key; a sentinel is used."""
        cfg = ProviderConfig(
            name="local",
            protocol="openai-completions",
            base_url="http://localhost:8000/v1",
            api_key="none",
            models=["Qwen3-32B"],
        )
        provider = create_provider_from_config(cfg)
        assert provider is not None

    def test_anthropic_without_key_raises(self) -> None:
        cfg = ProviderConfig(
            name="anthropic",
            protocol="anthropic-messages",
            base_url="https://api.anthropic.com",
            models=["claude-sonnet-4-5"],
        )
        with pytest.raises(ProviderBuildError):
            create_provider_from_config(cfg)

    def test_known_protocols_cover_factories(self) -> None:
        assert {"anthropic-messages", "openai-completions", "openai-responses", "google-genai",
                "mock"} <= known_protocols()


def test_default_config_path_is_platform_layout() -> None:
    path = default_config_path(Path("/home/x"))
    assert path == Path("/home/x/.config/agent-code/settings.json")


def test_create_provider_rejects_undeclared(tmp_path: Path) -> None:
    import agent_code.llm as llm

    with pytest.raises(ValueError, match="unknown provider"):
        llm.create_provider("anthropic", None)


def test_create_provider_builds_declared(tmp_path: Path) -> None:
    import agent_code.llm as llm

    _write_settings(
        tmp_path,
        {
            "providers": {
                "p": {
                    "protocol": "openai-completions",
                    "base_url": "http://localhost:8000/v1",
                    "api_key": "none",
                    "models": ["m1"],
                }
            }
        },
    )
    provider = llm.create_provider("p", None)
    assert provider is not None

