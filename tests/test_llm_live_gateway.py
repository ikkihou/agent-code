"""Live integration tests against the local magpie gateway (skipped when absent).

magpie (usemagpie.ai) reverse-proxies every protocol the adapters speak on one
port, so the suite exercises all of them against real HTTP without touching any
vendor directly. The tests consume the user's own allowance minimally: short
prompts, tiny max_tokens, one round-trip each.
"""

from __future__ import annotations

import os
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from agent_code.llm.base import ModelResponse, ModelStreamEvent
from agent_code.llm.protocols.anthropic_messages import AnthropicProvider
from agent_code.llm.protocols.openai_completions import OpenAICompletionsProvider
from agent_code.llm.protocols.openai_responses import OpenAIResponsesProvider
from agent_code.llm.types import ToolCall, user_message

MAGPIE_BASE = "http://127.0.0.1:3425"
CHAT_MODEL = "workbuddy/deepseek-v4.1-flash"
RESPONSES_MODEL = "codex/gpt-5.6-luna"


def _magpie_available() -> bool:
    if not os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        return False
    try:
        response = httpx.get(f"{MAGPIE_BASE}/api/hello", timeout=2.0)
    except httpx.HTTPError:
        return False
    data = response.json() if response.status_code == 200 else {}
    return data.get("name") == "magpie"


def _key() -> str:
    return os.environ["ANTHROPIC_AUTH_TOKEN"]


@pytest.fixture(scope="module")
def _gateway() -> None:
    if not _magpie_available():
        pytest.skip("magpie gateway not reachable on 127.0.0.1:3425")


async def _drain(stream: AsyncIterator[ModelStreamEvent]) -> tuple[list[str], ModelResponse | None]:
    """Await a provider stream, returning (text deltas, final response)."""
    deltas: list[str] = []
    final: ModelResponse | None = None
    async for event in stream:
        if event.type == "text_delta" and event.text:
            deltas.append(event.text)
        elif event.type == "completed":
            final = event.response
    return deltas, final


@pytest.mark.asyncio
async def test_chat_completions_live(_gateway: object) -> None:
    provider = OpenAICompletionsProvider(
        model=CHAT_MODEL,
        api_key=_key(),
        base_url=f"{MAGPIE_BASE}/v1",
        max_tokens=60,
    )
    deltas, final = await _drain(provider.complete_stream([user_message("Say exactly: gateway-ok")]))
    assert deltas, "expected streamed deltas"
    assert final is not None
    assert final.text is not None and "gateway-ok" in final.text
    assert final.stop_reason == "end_turn"
    assert final.usage is not None and final.usage.input_tokens > 0


@pytest.mark.asyncio
async def test_chat_completions_tool_roundtrip_live(_gateway: object) -> None:
    """Tool call out, synthetic result back, final answer in — the loop's core path."""
    tool = type(
        "T",
        (),
        {
            "name": "get_weather",
            "description": "Get weather for a city",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    )()
    provider = OpenAICompletionsProvider(
        model=CHAT_MODEL,
        api_key=_key(),
        base_url=f"{MAGPIE_BASE}/v1",
        max_tokens=200,
    )
    messages: list[Any] = [user_message("What's the weather in Tokyo? Use the tool.")]
    final = None
    for _step in range(2):
        _, final = await _drain(provider.complete_stream(messages, tools=[tool]))
        assert final is not None
        if not final.tool_calls:
            break
        call: ToolCall = final.tool_calls[0]
        messages.append({"role": "assistant", "content": final.assistant_content})
        messages.append(
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": call.id,
                        "content": "22C sunny",
                        "is_error": False,
                    }
                ],
            }
        )
    assert final is not None and final.text is not None and "22" in final.text


@pytest.mark.asyncio
async def test_openai_responses_live(_gateway: object) -> None:
    provider = OpenAIResponsesProvider(
        model=RESPONSES_MODEL,
        api_key=_key(),
        base_url=f"{MAGPIE_BASE}/v1",
        max_output_tokens=100,
    )
    deltas, final = await _drain(provider.complete_stream([user_message("Say exactly: responses-ok")]))
    assert deltas
    assert final is not None
    assert final.text is not None and "responses-ok" in final.text


@pytest.mark.asyncio
async def test_anthropic_messages_live(_gateway: object) -> None:
    provider = AnthropicProvider(
        model=CHAT_MODEL,
        base_url=MAGPIE_BASE,
        max_tokens=60,
        thinking_budget=None,
        api_key=_key(),
    )
    deltas, final = await _drain(provider.complete_stream([user_message("Say exactly: anthropic-ok")]))
    assert deltas
    assert final is not None
    assert final.text is not None and "anthropic-ok" in final.text
