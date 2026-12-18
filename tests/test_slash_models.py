"""``/models`` command tests: listing, provider/model switching, and state updates.

All tests run against an isolated HOME with an explicit settings.json — the
command must list exactly what the file declares, nothing else.
"""

from __future__ import annotations

import json
from collections.abc import Generator
from pathlib import Path

import pytest

from agent_code.runtime import RuntimeState
from agent_code.slash import SlashContext, dispatch_slash


@pytest.fixture(autouse=True)
def _isolated_home(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Generator[None, None, None]:
    monkeypatch.setenv("HOME", str(tmp_path))
    monkeypatch.setenv("USERPROFILE", str(tmp_path))
    from agent_code.llm.config import reset_settings_cache

    reset_settings_cache()
    yield
    reset_settings_cache()


def _write_settings(home: Path, data: dict) -> None:
    config_dir = home / ".config" / "agent-code"
    config_dir.mkdir(parents=True, exist_ok=True)
    (config_dir / "settings.json").write_text(json.dumps(data), encoding="utf-8")
    from agent_code.llm.config import reset_settings_cache

    reset_settings_cache()


STANDARD = {
    "providers": {
        "magpie": {
            "protocol": "openai-completions",
            "base_url": "http://127.0.0.1:3425/v1",
            "api_key": "none",
            "models": ["workbuddy/auto", "workbuddy/deepseek-v4.1-flash"],
            "default_model": "workbuddy/auto",
        },
        "deepseek": {
            "protocol": "openai-completions",
            "base_url": "https://api.deepseek.com/v1",
            "api_key_env": "DEEPSEEK_API_KEY",
            "models": ["deepseek-chat", "deepseek-reasoner"],
            "default_model": "deepseek-chat",
        },
    }
}


def _ctx(state: RuntimeState | None, provider: str = "magpie", model: str = "workbuddy/auto") -> SlashContext:
    if state is not None and state.provider == "mock":
        state.provider = provider
        state.model = model
    return SlashContext(
        cwd=Path("/tmp/project"),
        permission_mode="default",
        model=model,
        provider=provider,
        session_id=None,
        state=state,
    )


def test_models_lists_only_declared_providers(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    result = dispatch_slash("/models", _ctx(None))
    assert result.handled
    assert "magpie" in result.message and "openai-completions" in result.message
    assert "deepseek [openai-completions]" in result.message
    assert "anthropic" not in result.message  # not declared -> does not exist


def test_models_marks_current_provider(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    result = dispatch_slash("/models", _ctx(None, provider="magpie"))
    assert "magpie *" in result.message


def test_models_switch_provider_sets_default_model(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    state = RuntimeState()
    result = dispatch_slash("/models deepseek", _ctx(state))
    assert result.handled
    assert state.provider == "deepseek"
    assert state.model == "deepseek-chat"


def test_models_switch_provider_and_model(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    state = RuntimeState()
    result = dispatch_slash("/models deepseek/deepseek-reasoner", _ctx(state))
    assert state.provider == "deepseek"
    assert state.model == "deepseek-reasoner"
    assert "applies next turn" in result.message


def test_models_switch_unknown_provider_reports(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    state = RuntimeState()
    result = dispatch_slash("/models nothere", _ctx(state))
    assert "unknown provider: nothere" in result.message
    assert state.provider == "magpie"  # unchanged (was passed via _ctx)


def test_models_switch_unknown_model_reports(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    state = RuntimeState()
    result = dispatch_slash("/models deepseek/nope", _ctx(state))
    assert "has no model 'nope'" in result.message
    assert state.provider == "magpie"  # unchanged


def test_models_without_state_reports_unavailable(tmp_path: Path) -> None:
    _write_settings(tmp_path, STANDARD)
    result = dispatch_slash("/models deepseek", _ctx(None))
    assert "unavailable" in result.message


def test_models_empty_settings_says_nothing_configured(tmp_path: Path) -> None:
    result = dispatch_slash("/models", _ctx(None))
    assert result.handled
    assert "magpie" not in result.message
