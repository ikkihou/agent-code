"""Steering and follow-up message queues for the core agent loop."""

from __future__ import annotations

from typing import Any, Generic, Literal, TypeVar

QueueMode = Literal["all", "one-at-a-time"]

T = TypeVar("T")


class PendingMessageQueue(Generic[T]):
    """FIFO message queue supporting ``all`` or ``one-at-a-time`` drain modes."""

    def __init__(self, mode: QueueMode = "one-at-a-time") -> None:
        self.mode: QueueMode = mode
        self._messages: list[T] = []

    def enqueue(self, message: T) -> None:
        """Append ``message`` to the tail of the queue."""
        self._messages.append(message)

    def has_items(self) -> bool:
        """Return True when at least one message is queued."""
        return len(self._messages) > 0

    def peek(self) -> list[T]:
        """Return the items that the next ``drain()`` call would consume."""
        if self.mode == "all":
            return list(self._messages)
        return [self._messages[0]] if self._messages else []

    def drain(self) -> list[T]:
        """Remove and return items according to ``self.mode``."""
        drained = self.peek()
        self._messages = self._messages[len(drained) :]
        return drained

    def snapshot(self) -> list[T]:
        """Return a copy of all queued items without consuming them."""
        return list(self._messages)

    def clear(self) -> None:
        """Remove all queued items."""
        self._messages.clear()


class AgentQueues:
    """Paired steering and follow-up queues for an agent run."""

    def __init__(
        self,
        *,
        steering_mode: QueueMode = "one-at-a-time",
        follow_up_mode: QueueMode = "one-at-a-time",
    ) -> None:
        self.steering: PendingMessageQueue[dict[str, Any]] = PendingMessageQueue(steering_mode)
        self.follow_up: PendingMessageQueue[dict[str, Any]] = PendingMessageQueue(follow_up_mode)

    @property
    def steering_mode(self) -> QueueMode:
        return self.steering.mode

    @steering_mode.setter
    def steering_mode(self, mode: QueueMode) -> None:
        self.steering.mode = mode

    @property
    def follow_up_mode(self) -> QueueMode:
        return self.follow_up.mode

    @follow_up_mode.setter
    def follow_up_mode(self, mode: QueueMode) -> None:
        self.follow_up.mode = mode

    def steer(self, message: dict[str, Any]) -> None:
        """Queue a message to be injected after the current turn finishes."""
        self.steering.enqueue(message)

    def follow_up_message(self, message: dict[str, Any]) -> None:
        """Queue a message to run only after the agent would otherwise stop."""
        self.follow_up.enqueue(message)

    def drain_steering(self) -> list[dict[str, Any]]:
        """Drain pending steering messages according to ``steering_mode``."""
        return self.steering.drain()

    def drain_follow_up(self) -> list[dict[str, Any]]:
        """Drain pending follow-up messages according to ``follow_up_mode``."""
        return self.follow_up.drain()

    def has_queued_messages(self) -> bool:
        """Return True when either steering or follow-up queue has items."""
        return self.steering.has_items() or self.follow_up.has_items()

    def peek_queued_messages(self) -> list[dict[str, Any]]:
        """Preview messages selected for the next turn without consuming them."""
        steering = self.steering.peek()
        return steering if steering else self.follow_up.peek()

    def clear_all(self) -> None:
        """Clear both steering and follow-up queues."""
        self.steering.clear()
        self.follow_up.clear()
