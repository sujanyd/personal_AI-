"""Background scheduler for reminders and proactive routines.

A reminder whose text starts with ``run:`` is a *routine*: when it fires, the text after the
prefix is sent through the agent as if the user had asked it ("run: give me my morning
briefing" every day at 8am). Plain reminders are simply announced.
"""

from __future__ import annotations

import asyncio
import contextlib
import logging
import time
from collections.abc import Awaitable, Callable

from jarvis.events import EventBus
from jarvis.memory.store import MemoryStore

log = logging.getLogger(__name__)

ROUTINE_PREFIX = "run:"
RoutineRunner = Callable[[str, str], Awaitable[str]]


class Scheduler:
    def __init__(
        self,
        memory: MemoryStore,
        bus: EventBus,
        *,
        poll_s: float = 1.0,
        clock: Callable[[], float] = time.time,
    ) -> None:
        self.memory = memory
        self.bus = bus
        self.poll_s = poll_s
        self.clock = clock
        self.routine_runner: RoutineRunner | None = None
        self._task: asyncio.Task[None] | None = None
        self._wake = asyncio.Event()
        self.fired = 0

    def start(self) -> None:
        if self._task is None or self._task.done():
            self._task = asyncio.create_task(self._loop(), name="jarvis-scheduler")

    async def stop(self) -> None:
        if self._task:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None

    def poke(self) -> None:
        """Re-check immediately (called after a reminder is added)."""
        self._wake.set()

    async def tick(self) -> int:
        """Fire everything that is due. Returns how many fired. Public for tests."""
        due = self.memory.due_reminders(self.clock())
        for rem in due:
            self.memory.complete_reminder(rem["id"], rem["every_s"], rem["due_at"])
            text: str = rem["text"]
            payload = {"id": rem["id"], "text": text, "recurring": bool(rem["every_s"])}
            if text.lower().startswith(ROUTINE_PREFIX) and self.routine_runner:
                prompt = text[len(ROUTINE_PREFIX) :].strip()
                try:
                    payload["result"] = await self.routine_runner(prompt, rem["session_id"])
                except Exception as exc:
                    log.exception("routine %s failed", rem["id"])
                    payload["error"] = str(exc)
            self.bus.emit("reminder.fired", session_id=rem["session_id"], **payload)
            self.fired += 1
        return len(due)

    async def _loop(self) -> None:
        while True:
            try:
                await self.tick()
            except Exception:
                log.exception("scheduler tick failed")
            nxt = self.memory.next_due()
            wait = self.poll_s if nxt is None else max(0.05, min(self.poll_s, nxt - self.clock()))
            self._wake.clear()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(self._wake.wait(), wait)
