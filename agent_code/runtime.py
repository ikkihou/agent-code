"""Shared runtime state across turns, tools, and UI frontends."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Queue
from typing import Any

from .context import ContextBudget
from .scheduler import CronScheduler

PromptRequest = dict[str, Any]
PromptFallback = Callable[[], Any]
PromptAsker = Callable[[PromptRequest | PromptFallback], Any]

PERMISSION_MODES: tuple[str, ...] = ("default", "acceptEdits", "plan", "fullAccess")


@dataclass
class TodoItem:
    """Single task entry tracked in the session todo list."""

    content: str
    status: str
    active_form: str


@dataclass
class RuntimeState:
    """Mutable session state shared by the agent loop, tools, and REPL."""

    permission_mode: str = "default"
    model: str = "deepseek-v4-flash"
    provider: str = "anthropic"
    context_budget: ContextBudget | None = None
    abort_event: threading.Event = field(default_factory=threading.Event)
    input_queue: Queue[str] = field(default_factory=Queue)
    todo_store: list[TodoItem] = field(default_factory=list)
    asker: PromptAsker | None = None
    scheduler: CronScheduler | None = None

    def cycle_permission_mode(self) -> str:
        """Advance to the next permission mode and return it."""
        idx = (
            PERMISSION_MODES.index(self.permission_mode)
            if self.permission_mode in PERMISSION_MODES
            else 0
        )
        self.permission_mode = PERMISSION_MODES[(idx + 1) % len(PERMISSION_MODES)]
        return self.permission_mode
