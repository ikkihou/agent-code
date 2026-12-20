from __future__ import annotations

from typing import Any

from agent_code.coding_agent import RuntimeState
from agent_code.coding_agent.core import approval


async def test_confirm_command_uses_structured_request_for_interactive_asker() -> None:
    requests: list[dict[str, Any]] = []

    async def asker(request: Any) -> Any:
        requests.append(request)
        return True

    state = RuntimeState(asker=asker)
    assert await approval.confirm_command(state, "echo hi") is True

    assert requests == [
        {
            "type": "confirm",
            "message": "Run this command?",
            "default": False,
            "header": "⏸ bash echo hi — waiting for approval",
            "detail": "echo hi",
        }
    ]


async def test_prompt_single_choice_uses_structured_request_for_interactive_asker() -> None:
    requests: list[dict[str, Any]] = []

    async def asker(request: Any) -> Any:
        requests.append(request)
        return "2"

    state = RuntimeState(asker=asker)
    assert await approval.prompt_single_choice(state, "Pick one", ["A", "B"]) == "B"

    assert requests == [
        {
            "type": "choice",
            "question": "Pick one",
            "labels": ["A", "B"],
            "default": 0,
        }
    ]


async def test_confirm_edit_passes_detail_in_request() -> None:
    requests: list[dict[str, Any]] = []

    async def asker(request: Any) -> Any:
        requests.append(request)
        return True

    state = RuntimeState(asker=asker)
    assert await approval.confirm_edit(state, "a.py", detail="--- a/a.py\n+++ b/a.py\n") is True

    assert requests == [
        {
            "type": "confirm",
            "message": "Apply this edit to a.py?",
            "default": False,
            "header": "⏸ diff a.py — waiting for approval",
            "detail": "--- a/a.py\n+++ b/a.py\n",
        }
    ]
