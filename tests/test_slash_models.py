"""``/models`` command tests: listing, provider/model switching, and state updates."""

from __future__ import annotations

from pathlib import Path

import pytest

from agent_code.runtime import RuntimeState
from agent_code.slash import SlashContext, dispatch_slash


def _ctx(state: RuntimeState | None, provider: str = "mock", model: str = "mock-1") -> SlashContext:
    return SlashContext(
        cwd=Path("/tmp/project"),
        permission_mode="default",
        model=model,
        provider=provider,
        session_id=None,
        state=state,
    )


def test_models_lists_configured_providers() -> None:
    result = dispatch_slash("/models", _ctx(None))
    assert result.handled
    assert "anthropic [anthropic-messages]" in result.message
    assert "deepseek [openai-completions]" in result.message
    assert "/models <provider>" in result.message


def test_models_marks_current_provider() -> None:
    result = dispatch_slash("/models", _ctx(None, provider="mock"))
    assert "mock *" in result.message


def test_models_switch_provider_sets_default_model() -> None:
    state = RuntimeState()
    result = dispatch_slash("/models deepseek", _ctx(state))
    assert result.handled
    assert state.provider == "deepseek"
    assert state.model == "deepseek-chat"


def test_models_switch_provider_and_model() -> None:
    state = RuntimeState()
    result = dispatch_slash("/models deepseek/deepseek-reasoner", _ctx(state))
    assert state.provider == "deepseek"
    assert state.model == "deepseek-reasoner"
    assert "applies next turn" in result.message


def test_models_switch_unknown_provider_reports() -> None:
    state = RuntimeState()
    result = dispatch_slash("/models nothere", _ctx(state))
    assert "unknown provider: nothere" in result.message
    assert state.provider == "anthropic"


def test_models_switch_unknown_model_reports() -> None:
    state = RuntimeState()
    result = dispatch_slash("/models deepseek/nope", _ctx(state))
    assert "has no model 'nope'" in result.message
    assert state.provider == "anthropic"


def test_models_without_state_reports_unavailable() -> None:
    result = dispatch_slash("/models deepseek", _ctx(None))
    assert "unavailable" in result.message


def test_models_works_with_custom_config_entry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom llm.json entries are listable and switchable like built-ins."""
    config_dir = tmp_path / ".config" / "agent-code"
    config_dir.mkdir(parents=True)
    (config_dir / "llm.json").write_text(
        '{"providers": {"local-vllm": {"protocol": "openai-completions",'
        ' "base_url": "http://localhost:8000/v1", "api_key": "none",'
        ' "models": ["Qwen3-32B"]}}}',
        encoding="utf-8",
    )
    monkeypatch.setenv("HOME", str(tmp_path))
    from agent_code.llm.config import default_config_path

    assert default_config_path() == config_dir / "llm.json"

    state = RuntimeState()
    result = dispatch_slash("/models", _ctx(state))
    assert "local-vllm [openai-completions]: Qwen3-32B" in result.message

    result = dispatch_slash("/models local-vllm/Qwen3-32B", _ctx(state))
    assert state.provider == "local-vllm"
    assert state.model == "Qwen3-32B"
