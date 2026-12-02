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
    on_preferences_changed: Callable[[], None] | None = None
    _lock: threading.RLock = field(
        default_factory=threading.RLock,
        init=False,
        repr=False,
        compare=False,
    )

    def set_permission_mode(self, mode: str) -> None:
        """Set the permission mode and persist the change when a listener is attached."""
        with self._lock:
            if self.permission_mode == mode:
                return
            self.permission_mode = mode
            callback = self.on_preferences_changed
        if callback is not None:
            callback()

    def set_model(self, model: str) -> None:
        """Set the active model and persist the change when a listener is attached."""
        with self._lock:
            if self.model == model:
                return
            self.model = model
            callback = self.on_preferences_changed
        if callback is not None:
            callback()

    def _notify_preferences_changed(self) -> None:
        """Invoke the persistence callback if the frontend registered one."""
        with self._lock:
            callback = self.on_preferences_changed
        if callback is not None:
            callback()

    def cycle_permission_mode(self) -> str:
        """Advance to the next permission mode and return it."""
        with self._lock:
            idx = (
                PERMISSION_MODES.index(self.permission_mode)
                if self.permission_mode in PERMISSION_MODES
                else 0
            )
            next_mode = PERMISSION_MODES[(idx + 1) % len(PERMISSION_MODES)]
            self.set_permission_mode(next_mode)
            return self.permission_mode

    def get_todos(self) -> list[TodoItem]:
        """Return a thread-safe snapshot of the current todo items."""
        with self._lock:
            return list(self.todo_store)

    def set_todos(self, items: list[TodoItem]) -> None:
        """Replace the session todo list atomically."""
        with self._lock:
            self.todo_store = list(items)

    def clear_todos(self) -> None:
        """Clear all items from the session todo list atomically."""
        with self._lock:
            self.todo_store.clear()
