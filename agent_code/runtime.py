"""Shared runtime state across turns, tools, and UI frontends."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field
from queue import Empty, Queue
from typing import Any

from .context import ContextBudget
from .scheduler import CronScheduler

PromptRequest = dict[str, Any]
PromptFallback = Callable[[], Any]
PromptAsker = Callable[[PromptRequest | PromptFallback], Any]

PERMISSION_MODES: tuple[str, ...] = ("default", "acceptEdits", "plan", "fullAccess")


@dataclass(frozen=True)
class QueuedPrompt:
    """User prompt waiting in the turn queue or promoted for mid-turn steering."""

    prompt: str
    display: str = ""

    def __post_init__(self) -> None:
        if not self.display:
            object.__setattr__(self, "display", self.prompt)


def _coerce_queued_prompt(item: QueuedPrompt | str) -> QueuedPrompt:
    """Normalize a raw prompt string or QueuedPrompt into a QueuedPrompt."""
    if isinstance(item, QueuedPrompt):
        return item
    text = str(item)
    return QueuedPrompt(prompt=text, display=text)


def _drain_queue(q: Queue[QueuedPrompt | str]) -> list[QueuedPrompt]:
    """Remove and return all currently queued items in FIFO order."""
    items: list[QueuedPrompt] = []
    while not q.empty():
        try:
            items.append(_coerce_queued_prompt(q.get_nowait()))
        except Empty:
            break
    return items


def _snapshot_queue(q: Queue[QueuedPrompt | str]) -> list[str]:
    """Return display strings for all items currently in ``q`` without consuming them."""
    items = _drain_queue(q)
    for item in items:
        q.put_nowait(item)
    return [item.display for item in items]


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
    input_queue: Queue[QueuedPrompt | str] = field(default_factory=Queue)
    steer_queue: Queue[QueuedPrompt | str] = field(default_factory=Queue)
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

    def enqueue_input(self, prompt: str, *, display: str | None = None) -> None:
        """Append a user prompt to the normal pending queue."""
        with self._lock:
            self.input_queue.put(
                QueuedPrompt(
                    prompt=prompt,
                    display=display if display is not None else prompt,
                )
            )

    def promote_to_steer(self) -> int:
        """Move all currently queued prompts into ``steer_queue`` and return the count moved."""
        with self._lock:
            items = _drain_queue(self.input_queue)
            for item in items:
                self.steer_queue.put(item)
            return len(items)

    def drain_steer(self) -> list[QueuedPrompt]:
        """Atomically remove and return all pending steer prompts in FIFO order."""
        with self._lock:
            return _drain_queue(self.steer_queue)

    def drain_input(self) -> list[QueuedPrompt]:
        """Atomically remove and return all pending normal-queue prompts in FIFO order."""
        with self._lock:
            return _drain_queue(self.input_queue)

    def pending_prompts_snapshot(self) -> tuple[list[str], list[str]]:
        """Return ``(queued_displays, steering_displays)`` without consuming either queue."""
        with self._lock:
            return _snapshot_queue(self.input_queue), _snapshot_queue(self.steer_queue)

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
