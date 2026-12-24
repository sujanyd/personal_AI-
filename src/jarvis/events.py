"""A tiny async pub/sub bus.

Every interesting thing Jarvis does (a token streamed, a tool started, an approval needed, a
reminder fired) is published here as an :class:`Event`. The web HUD, the CLI and the trace
recorder are all just subscribers, so the agent never needs to know who is watching.
"""

from __future__ import annotations

import asyncio
import contextlib
import time
import uuid
from collections.abc import AsyncIterator
from dataclasses import asdict, dataclass, field
from typing import Any, Literal

EventType = Literal[
    "run.started",
    "run.finished",
    "run.failed",
    "text.delta",
    "thinking",
    "tool.started",
    "tool.finished",
    "approval.requested",
    "approval.resolved",
    "reminder.fired",
    "memory.saved",
    "notice",
    "mode.changed",
    "agent.lifecycle",
    "agent.message",
    "workflow.started",
    "workflow.finished",
    "task.assigned",
    "task.completed",
    "task.failed",
]


@dataclass(slots=True)
class Event:
    type: EventType
    data: dict[str, Any] = field(default_factory=dict)
    run_id: str | None = None
    session_id: str | None = None
    ts: float = field(default_factory=time.time)
    id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class EventBus:
    """Fan-out bus with bounded per-subscriber queues (slow consumers drop, never block)."""

    def __init__(self, queue_size: int = 1000) -> None:
        self._subscribers: set[asyncio.Queue[Event]] = set()
        self._queue_size = queue_size
        self.dropped = 0

    def publish(self, event: Event) -> None:
        for queue in list(self._subscribers):
            try:
                queue.put_nowait(event)
            except asyncio.QueueFull:
                self.dropped += 1

    def emit(
        self,
        type_: EventType,
        run_id: str | None = None,
        session_id: str | None = None,
        **data: Any,
    ) -> Event:
        event = Event(type=type_, data=data, run_id=run_id, session_id=session_id)
        self.publish(event)
        return event

    @contextlib.asynccontextmanager
    async def subscribe(self) -> AsyncIterator[asyncio.Queue[Event]]:
        queue: asyncio.Queue[Event] = asyncio.Queue(maxsize=self._queue_size)
        self._subscribers.add(queue)
        try:
            yield queue
        finally:
            self._subscribers.discard(queue)

    @property
    def subscriber_count(self) -> int:
        return len(self._subscribers)
