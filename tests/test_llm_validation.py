"""Unit tests for tool argument validation and adapter-side argument parsing."""

from __future__ import annotations

import pytest

from agent_code.llm.validation import (
    ToolArgumentError,
    coerce_tool_arguments,
    parse_tool_arguments,
    validate_tool_arguments,
)

SCHEMA = {
    "type": "object",
    "properties": {
        "path": {"type": "string"},
        "limit": {"type": "integer"},
        "replace_all": {"type": "boolean"},
        "mode": {"type": "string", "enum": ["a", "b"]},
        "todos": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "content": {"type": "string"},
                    "status": {"type": "string", "enum": ["pending", "completed"]},
                },
                "required": ["content", "status"],
            },
        },
    },
    "required": ["path"],
}


def test_valid_arguments_pass() -> None:
    validate_tool_arguments("t", SCHEMA, {"path": "a.py", "limit": 5, "replace_all": True})


def test_missing_required_property_is_reported_with_the_tool_name() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments("read_file", SCHEMA, {"limit": 5})
    message = str(info.value)
    assert 'Invalid arguments for tool "read_file"' in message
    assert "missing required property 'path'" in message
    # The model must see what it actually sent, not only what was wrong.
    assert '"limit": 5' in message


def test_wrong_type_is_reported_with_path_and_actual_type() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments("t", SCHEMA, {"path": "a", "limit": "5"})
    assert "limit: expected integer, got string" in str(info.value)


def test_boolean_is_not_an_integer() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments("t", SCHEMA, {"path": "a", "limit": True})
    assert "limit: expected integer, got boolean" in str(info.value)


def test_integral_float_counts_as_integer() -> None:
    """Some providers serialize integer parameters as ``5.0``."""
    validate_tool_arguments("t", SCHEMA, {"path": "a", "limit": 5.0})


def test_enum_violation_lists_the_allowed_values() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments("t", SCHEMA, {"path": "a", "mode": "c"})
    assert "mode: 'c' is not one of: a, b" in str(info.value)


def test_array_items_are_validated_with_indexed_paths() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments(
            "t", SCHEMA, {"path": "a", "todos": [{"content": "x", "status": "pending"}, {"content": "y"}]}
        )
    assert "todos[1]: missing required property 'status'" in str(info.value)


def test_non_object_arguments_are_rejected() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments("t", SCHEMA, ["path"])
    assert "expected an object, got array" in str(info.value)


def test_schema_without_properties_accepts_any_object() -> None:
    validate_tool_arguments("t", {"type": "object", "properties": {}, "required": []}, {"x": 1})
    validate_tool_arguments("t", None, {"x": 1})


def test_unknown_type_keyword_does_not_reject() -> None:
    validate_tool_arguments("t", {"type": "object", "properties": {"x": {"type": "date"}}}, {"x": 1})


def test_long_arguments_are_truncated_in_the_message() -> None:
    with pytest.raises(ToolArgumentError) as info:
        validate_tool_arguments("t", SCHEMA, {"path": "a", "limit": "x" * 5000})
    assert "chars elided" in str(info.value)


# ---- adapter-side parsing ---------------------------------------------------


def test_parse_tool_arguments_accepts_an_object() -> None:
    assert parse_tool_arguments('{"path": "a"}') == ({"path": "a"}, None)


def test_parse_tool_arguments_treats_empty_text_as_no_arguments() -> None:
    assert parse_tool_arguments("") == ({}, None)
    assert parse_tool_arguments("   ") == ({}, None)


def test_parse_tool_arguments_reports_truncated_json_with_the_raw_text() -> None:
    """A truncated call must not look like a call that forgot its arguments."""
    arguments, error = parse_tool_arguments('{"path": "a')
    assert arguments is None
    assert error is not None
    # The model sees its own text verbatim, not an escaped copy of it.
    assert error.endswith('Received arguments:\n{"path": "a')


def test_parse_tool_arguments_rejects_a_non_object_payload() -> None:
    arguments, error = parse_tool_arguments("[1, 2]")
    assert arguments is None
    assert error is not None
    assert "expected a JSON object, got array" in error


def test_coerce_tool_arguments_handles_decoded_payloads() -> None:
    assert coerce_tool_arguments({"a": 1}) == ({"a": 1}, None)
    assert coerce_tool_arguments(None) == ({}, None)  # a no-argument call
    arguments, error = coerce_tool_arguments("nope")
    assert arguments is None
    assert error is not None
