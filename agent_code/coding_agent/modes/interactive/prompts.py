"""Typed prompt requests and pure answer/formatting policy for interactive prompts."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from rich.text import Text

from agent_code.coding_agent import PromptRequest
from agent_code.presentation import OutputChunk, Span, cap_preview_lines


@dataclass(frozen=True)
class ConfirmPrompt:
    """A yes/no confirmation request."""

    message: str
    default: bool = False
    header: str = ""
    body: str = ""
    detail: str = ""


@dataclass(frozen=True)
class ChoicePrompt:
    """A single-choice request with a cancel/skip option."""

    question: str
    labels: tuple[str, ...] = ()
    default: int = 0
    cancel_label: str = "Skip / Other"
    header: str = ""
    body: str = ""
    detail: str = ""


PromptModel = ConfirmPrompt | ChoicePrompt
PromptLike = PromptModel | Mapping[str, Any]


def _mapping_int(value: Any, default: int = 0) -> int:
    """Coerce a mapping value to ``int``, falling back to ``default``."""
    try:
        return int(value)
    except TypeError, ValueError:
        return default


def parse_prompt_request(request: PromptLike) -> PromptModel:
    """Normalize a raw core ``PromptRequest`` mapping into a typed prompt model."""
    if isinstance(request, ConfirmPrompt | ChoicePrompt):
        return request
    header = str(request.get("header") or "")
    body = str(request.get("body") or "")
    detail = str(request.get("detail") or "")
    if request.get("type") == "choice":
        return ChoicePrompt(
            question=str(request.get("question") or ""),
            labels=tuple(str(label) for label in (request.get("labels") or [])),
            default=_mapping_int(request.get("default", 0)),
            cancel_label=str(request.get("cancel_label") or "Skip / Other"),
            header=header,
            body=body,
            detail=detail,
        )
    return ConfirmPrompt(
        message=str(request.get("message") or ""),
        default=bool(request.get("default", False)),
        header=header,
        body=body,
        detail=detail,
    )


def format_prompt_preview(request: PromptLike) -> str:
    """Format the approval header and diff/command/plan body shown in the Live area."""
    model = parse_prompt_request(request)
    parts: list[str] = []
    for key in ("header", "body", "detail"):
        value = str(getattr(model, key) or "").rstrip()
        if value:
            parts.append(value)
    return "\n".join(parts).rstrip() + ("\n" if parts else "")


def format_prompt_question(request: PromptLike) -> str:
    """Format the single-line question displayed in ``QuestionLine``."""
    model = parse_prompt_request(request)
    if isinstance(model, ChoicePrompt):
        return model.question or "Choose:"
    return model.message or "Confirm?"


def prompt_preview_lines(request: PromptLike) -> list[str]:
    """Return the capped Live-area preview lines for a prompt model."""
    return cap_preview_lines(format_prompt_preview(request).rstrip().splitlines())


def build_prompt_options(
    request: PromptLike,
) -> tuple[list[tuple[str, str]], int]:
    """Return ``([(hotkey, label), ...], default_index)`` for a confirm or choice request."""
    model = parse_prompt_request(request)
    if isinstance(model, ChoicePrompt):
        options = [(str(i), label) for i, label in enumerate(model.labels, 1)]
        options.append(("0", model.cancel_label))
        default_index = model.default if 0 <= model.default < len(model.labels) else 0
        return options, default_index

    options = [
        ("y", "Yes"),
        ("n", "No"),
    ]
    default_index = 0 if model.default else 1
    return options, default_index


def format_prompt_option(hotkey: str, description: str) -> Text:
    """Format an interactive confirm/choice option as plain ``hotkey  label`` text."""
    return Text(f"{hotkey}  {description}")


def prompt_answer(model: PromptModel, option_index: int) -> Any:
    """Map a 0-based option index to the value returned to the core tool policy."""
    if isinstance(model, ChoicePrompt):
        return str(option_index + 1) if 0 <= option_index < len(model.labels) else "0"
    return option_index == 0


def prompt_cancel_answer(model: PromptModel) -> Any:
    """Return the cancel answer used when the prompt is aborted before a choice."""
    if isinstance(model, ChoicePrompt):
        return "0"
    return False


def prompt_answer_display(model: PromptModel, option_index: int) -> str:
    """Return the human-readable answer label recorded in the transcript."""
    if isinstance(model, ChoicePrompt):
        if 0 <= option_index < len(model.labels):
            return model.labels[option_index]
        return "skip"
    return "yes" if option_index == 0 else "no"


def format_prompt_answer(request: PromptLike, answer: str) -> OutputChunk:
    """Format the settled question and user answer for the conversation log."""
    model = parse_prompt_request(request)
    if isinstance(model, ChoicePrompt):
        question = model.question or "Choose"
    else:
        question = model.message or "Confirm"
    lower = answer.lower()
    if lower.startswith("yes"):
        answer_role = "prompt.answer.yes"
    elif lower in ("no", "skip"):
        answer_role = "prompt.answer.no"
    else:
        answer_role = "prompt.answer"
    text = f"{question} → {answer}\n"
    spans = (
        Span(question, "prompt.question"),
        Span(" → ", "prompt.arrow"),
        Span(answer, answer_role),
        Span("\n"),
    )
    return OutputChunk(text, spans=spans)


__all__ = [
    "ChoicePrompt",
    "ConfirmPrompt",
    "PromptLike",
    "PromptModel",
    "PromptRequest",
    "build_prompt_options",
    "format_prompt_answer",
    "format_prompt_option",
    "format_prompt_preview",
    "format_prompt_question",
    "parse_prompt_request",
    "prompt_answer",
    "prompt_answer_display",
    "prompt_cancel_answer",
    "prompt_preview_lines",
]
