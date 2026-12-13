"""Tool argument validation against the JSON Schema subset the tools declare.

The schemas in ``Tool.parameters`` are sent to the model; this module is the other
half: it checks what the model actually sent before a tool runs. Without it a
malformed call reaches the tool, where ``int("abc")`` or ``item.get(...)`` raises
and the failure is reported as a tool crash instead of "your arguments were wrong".

Only the keywords the built-in tools use are implemented. Anything else in a schema
is ignored rather than guessed at.
"""

from __future__ import annotations

import json
from typing import Any

MAX_ERRORS = 12
MAX_REPORTED_TEXT = 2000


class ToolArgumentError(ValueError):
    """Raised when a tool call's arguments do not satisfy the tool's schema."""

    def __init__(self, tool_name: str, errors: list[str], arguments: Any) -> None:
        self.tool_name = tool_name
        self.errors = errors
        self.arguments = arguments
        super().__init__(self._render())

    def _render(self) -> str:
        """Build the model-facing message: what failed, and what was received."""
        shown = self.errors[:MAX_ERRORS]
        lines = [f'Invalid arguments for tool "{self.tool_name}":']
        lines.extend(f"  - {error}" for error in shown)
        if len(self.errors) > len(shown):
            lines.append(f"  ... and {len(self.errors) - len(shown)} more")
        lines.append("")
        lines.append("Received arguments:")
        lines.append(_dump(self.arguments))
        return "\n".join(lines)


def _dump(arguments: Any) -> str:
    """Render received arguments for an error message, bounded in size.

    Text is shown verbatim: it is already the model's own argument string, and
    escaping it would show the model something it never sent.
    """
    if isinstance(arguments, str):
        text = arguments
    else:
        try:
            text = json.dumps(arguments, ensure_ascii=False, default=str)
        except (TypeError, ValueError):
            text = str(arguments)
    if len(text) > MAX_REPORTED_TEXT:
        text = text[:MAX_REPORTED_TEXT] + f"... ({len(text) - MAX_REPORTED_TEXT} chars elided)"
    return text


def validate_tool_arguments(
    tool_name: str,
    schema: dict[str, Any] | None,
    arguments: Any,
) -> None:
    """Raise ``ToolArgumentError`` when ``arguments`` do not satisfy ``schema``.

    ``schema`` is the tool's ``parameters`` object. A schema without ``properties``
    (or ``None``) accepts any object.
    """
    if not isinstance(arguments, dict):
        raise ToolArgumentError(
            tool_name, [f"expected an object, got {_type_name(arguments)}"], arguments
        )
    if not isinstance(schema, dict):
        return

    errors: list[str] = []
    _check_object(schema, arguments, "", errors)
    if errors:
        raise ToolArgumentError(tool_name, errors, arguments)


def _type_name(value: Any) -> str:
    """Return the JSON Schema type name for a Python value."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int):
        return "integer"
    if isinstance(value, float):
        return "number"
    if isinstance(value, str):
        return "string"
    if isinstance(value, list):
        return "array"
    if isinstance(value, dict):
        return "object"
    return type(value).__name__


def _matches_type(value: Any, expected: str) -> bool:
    """Return True if ``value`` has the JSON Schema type ``expected``."""
    match expected:
        case "object":
            return isinstance(value, dict)
        case "array":
            return isinstance(value, list)
        case "string":
            return isinstance(value, str)
        case "integer":
            if isinstance(value, bool):
                return False
            # Providers sometimes serialize an integer parameter as 5.0.
            return isinstance(value, int) or (isinstance(value, float) and value.is_integer())
        case "number":
            return isinstance(value, (int, float)) and not isinstance(value, bool)
        case "boolean":
            return isinstance(value, bool)
        case "null":
            return value is None
    return True  # unknown type keyword: do not reject


def _check_object(schema: dict[str, Any], value: dict[str, Any], path: str, errors: list[str]) -> None:
    """Check ``required``, ``properties``, and ``additionalProperties: false``."""
    properties = schema.get("properties")
    properties = properties if isinstance(properties, dict) else {}

    for name in schema.get("required") or []:
        if isinstance(name, str) and name not in value:
            errors.append(f"{path or 'arguments'}: missing required property '{name}'")

    for name, subschema in properties.items():
        if name in value:
            _check_value(subschema, value[name], f"{path}.{name}" if path else name, errors)

    if schema.get("additionalProperties") is False:
        for name in value:
            if name not in properties:
                errors.append(f"{path or 'arguments'}: unexpected property '{name}'")


def _check_value(schema: Any, value: Any, path: str, errors: list[str]) -> None:
    """Recursively check one value against its schema."""
    if not isinstance(schema, dict):
        return

    expected = schema.get("type")
    if isinstance(expected, str) and not _matches_type(value, expected):
        errors.append(f"{path}: expected {expected}, got {_type_name(value)}")
        return  # further keywords would only produce noise

    enum = schema.get("enum")
    if isinstance(enum, list) and value not in enum:
        allowed = ", ".join(str(item) for item in enum)
        errors.append(f"{path}: {value!r} is not one of: {allowed}")

    items = schema.get("items")
    if isinstance(items, dict) and isinstance(value, list):
        for index, item in enumerate(value):
            _check_value(items, item, f"{path}[{index}]", errors)

    if isinstance(value, dict) and ("properties" in schema or "required" in schema):
        _check_object(schema, value, path, errors)


def coerce_tool_arguments(value: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Return ``(arguments, error)`` for an already-decoded argument payload.

    Providers that decode tool arguments themselves (Anthropic, Gemini) hand over a
    value; only an object is a usable argument set. An absent payload (``None``) is
    a no-argument call, not a malformed one.
    """
    if isinstance(value, dict):
        return value, None
    if value is None:
        return {}, None
    return None, (
        f"expected a JSON object, got {_type_name(value)}\n\nReceived arguments:\n{_dump(value)}"
    )


def parse_tool_arguments(raw: str) -> tuple[dict[str, Any] | None, str | None]:
    """Parse a model's tool-argument text into ``(arguments, error)``.

    ``raw`` is the exact text the provider streamed. On success the arguments are
    returned and ``error`` is None. On failure ``arguments`` is None and ``error``
    describes the problem and quotes what the model sent -- an empty dict would
    read as "you forgot the arguments" and send the model down the wrong path.
    """
    if not raw.strip():
        return {}, None  # a no-argument tool legitimately sends nothing
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        return None, (
            f"{exc.msg} at line {exc.lineno} column {exc.colno}"
            f"\n\nReceived arguments:\n{_dump(raw)}"
        )
    return coerce_tool_arguments(parsed)
