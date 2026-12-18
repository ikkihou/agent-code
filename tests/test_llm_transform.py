"""TransformMessage rule tests: thinking policy, id normalization, orphan compensation."""

from __future__ import annotations

from agent_code.llm.transform import (
    ProtocolConstraints,
    orphan_tool_use_ids,
    transform_messages,
)
from agent_code.llm.types import (
    assistant_message,
    convert_to_llm,
    custom_message,
    make_text_block,
    make_thinking_block,
    make_tool_result_block,
    set_provenance,
    system_message,
    tool_result_message,
    user_message,
)

NEVER = ProtocolConstraints(replay_thinking="never")
SAME_MODEL = ProtocolConstraints(
    replay_thinking="same_model", provider="anthropic", model="m1"
)


def _assistant_with_thinking(provider: str = "anthropic", model: str = "m1") -> dict:
    message = assistant_message(
        [
            make_thinking_block("thought", signature="sig"),
            make_text_block("answer"),
        ]
    )
    return set_provenance(message, provider, model)


class TestThinkingPolicy:
    def test_never_drops_all_thinking(self) -> None:
        messages = [_assistant_with_thinking()]
        out = transform_messages(messages, NEVER)
        types = [b["type"] for b in out[0]["content"]]
        assert "thinking" not in types
        assert out[0]["content"][0]["text"] == "answer"

    def test_same_model_keeps_provenanced_thinking(self) -> None:
        messages = [_assistant_with_thinking(provider="anthropic", model="m1")]
        out = transform_messages(messages, SAME_MODEL)
        thinking = [b for b in out[0]["content"] if b["type"] == "thinking"]
        assert len(thinking) == 1
        assert thinking[0]["signature"] == "sig"

    def test_same_model_drops_unprovenanced_thinking(self) -> None:
        message = assistant_message([make_thinking_block("t", "s"), make_text_block("a")])
        out = transform_messages([message], SAME_MODEL)
        assert all(b["type"] != "thinking" for b in out[0]["content"])

    def test_same_model_drops_other_model_thinking(self) -> None:
        messages = [_assistant_with_thinking(provider="openai", model="gpt")]
        out = transform_messages(messages, SAME_MODEL)
        assert all(b["type"] != "thinking" for b in out[0]["content"])

    def test_original_history_not_mutated(self) -> None:
        messages = [_assistant_with_thinking()]
        transform_messages(messages, NEVER)
        assert any(b["type"] == "thinking" for b in messages[0]["content"])


class TestIdNormalization:
    def test_non_compliant_ids_rewritten_consistently(self) -> None:
        tool_use = {
            "type": "tool_use",
            "id": "call abc$123",
            "name": "bash",
            "input": {"command": "ls"},
        }
        result = tool_result_message("call abc$123", "out", tool_name="bash")
        messages = [
            user_message("run"),
            assistant_message([tool_use]),
            result,
        ]
        out = transform_messages(messages, NEVER)
        use_id = out[1]["content"][0]["id"]
        result_id = out[2]["tool_call_id"]
        assert use_id == result_id
        assert "$" not in use_id and " " not in use_id

    def test_compliant_ids_untouched(self) -> None:
        tool_use = {"type": "tool_use", "id": "toolu_01", "name": "t", "input": {}}
        result = tool_result_message("toolu_01", "ok", tool_name="t")
        messages = [assistant_message([tool_use]), result]
        out = transform_messages(messages, NEVER)
        assert out[0]["content"][0]["id"] == "toolu_01"
        assert out[1]["tool_call_id"] == "toolu_01"

    def test_rewritten_ids_avoid_existing_valid_ids_and_respect_max_length(self) -> None:
        constraints = ProtocolConstraints(
            max_tool_call_id_length=8,
            supports_consecutive_user_messages=True,
        )
        messages = [
            assistant_message(
                [
                    {
                        "type": "tool_use",
                        "id": "call bad$1",
                        "name": "t",
                        "input": {},
                    }
                ]
            ),
            tool_result_message("call bad$1", "first", tool_name="t"),
            assistant_message(
                [
                    {
                        "type": "tool_use",
                        "id": "call_bad_0000",
                        "name": "t",
                        "input": {},
                    }
                ]
            ),
        ]
        out = transform_messages(messages, constraints)
        rewritten = out[0]["content"][0]["id"]
        assert len(rewritten) <= 8
        assert rewritten != out[2]["content"][0]["id"]
        assert out[1]["tool_call_id"] == rewritten


class TestOrphanCompensation:
    def test_orphan_tool_use_gets_synthetic_error(self) -> None:
        tool_use = {"type": "tool_use", "id": "orphan1", "name": "bash", "input": {}}
        messages = [user_message("go"), assistant_message([tool_use])]
        assert orphan_tool_use_ids(messages) == {"orphan1"}
        out = transform_messages(messages, NEVER)
        results = [
            m
            for m in out
            if m.get("role") == "tool_result" and m.get("tool_call_id") == "orphan1"
        ]
        assert len(results) == 1
        assert results[0]["is_error"] is True

    def test_answered_tool_use_untouched(self) -> None:
        tool_use = {"type": "tool_use", "id": "t1", "name": "bash", "input": {}}
        result = tool_result_message("t1", "ok", tool_name="bash")
        messages = [assistant_message([tool_use]), result]
        out = transform_messages(messages, NEVER)
        assert orphan_tool_use_ids(out) == set()


class TestConvertToLlm:
    def test_convert_to_llm_handles_all_message_variants(self) -> None:
        messages = [
            system_message("sys"),
            user_message("hello"),
            assistant_message([make_text_block("hi")]),
            tool_result_message("call-1", "done", tool_name="echo"),
            custom_message("reminder", "injected note", display=False),
            custom_message("secret", "hidden note", display=False, exclude_from_context=True),
            {"role": "notification", "text": "ui-only"},
        ]
        converted = convert_to_llm(messages)
        assert [m["role"] for m in converted] == [
            "system",
            "user",
            "assistant",
            "tool_result",
            "user",
        ]
        assert converted[3]["tool_call_id"] == "call-1"
        assert converted[4]["content"] == "injected note"


class TestRoleMerging:
    def test_consecutive_user_messages_merged_when_unsupported(self) -> None:
        constraints = ProtocolConstraints(supports_consecutive_user_messages=False)
        messages = [
            user_message("first"),
            user_message("second"),
            assistant_message([make_text_block("hi")]),
        ]
        out = transform_messages(messages, constraints)
        assert len(out) == 2
        assert out[0]["content"] == "first\n\nsecond"

    def test_consecutive_user_kept_when_supported(self) -> None:
        messages = [user_message("first"), user_message("second")]
        out = transform_messages(messages, NEVER)
        assert len(out) == 2

    def test_consecutive_list_user_messages_are_merged_when_unsupported(self) -> None:
        constraints = ProtocolConstraints(supports_consecutive_user_messages=False)
        messages = [
            user_message([make_text_block("first")]),
            user_message([make_text_block("second")]),
        ]
        out = transform_messages(messages, constraints)
        assert len(out) == 1
        assert [b["text"] for b in out[0]["content"]] == ["first", "second"]
