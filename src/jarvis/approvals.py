"""The permission gate between the model and anything with side effects.

Every tool call passes through :meth:`ApprovalGate.check`. Depending on the tool's risk tier
and the configured mode it is allowed, refused, or parked until a human answers in the HUD or
CLI. "Always allow this tool for this session" is supported so a user is not asked twenty times
while Jarvis writes a project.
"""

from __future__ import annotations

import asyncio
import uuid
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from jarvis.config import ApprovalMode
from jarvis.events import EventBus
from jarvis.tools.base import Risk, Tool


class Decision(StrEnum):
    AUTO = "auto"  # safe tool, no human needed
    APPROVED = "approved"
    DENIED = "denied"
    TIMEOUT = "timeout"
    POLICY = "policy"  # refused by configuration


@dataclass(slots=True)
class PendingApproval:
    id: str
    tool: str
    args: dict[str, Any]
    risk: str
    session_id: str
    future: asyncio.Future[tuple[bool, bool]] = field(repr=False)

    def public(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "tool": self.tool,
            "args": self.args,
            "risk": self.risk,
            "session_id": self.session_id,
        }


class ApprovalGate:
    def __init__(
        self, bus: EventBus, mode: ApprovalMode = ApprovalMode.ASK, timeout_s: float = 120.0
    ) -> None:
        self.bus = bus
        self.mode = mode
        self.timeout_s = timeout_s
        self._pending: dict[str, PendingApproval] = {}
        self._session_allow: dict[str, set[str]] = {}

    def needs_human(self, t: Tool) -> bool:
        if t.risk == Risk.SAFE:
            return False
        if self.mode == ApprovalMode.AUTO:
            return t.risk >= Risk.DANGER
        return True

    async def check(
        self, t: Tool, args: dict[str, Any], session_id: str, run_id: str | None = None
    ) -> Decision:
        if t.risk == Risk.SAFE:
            return Decision.AUTO
        if self.mode == ApprovalMode.DENY:
            return Decision.POLICY
        if not self.needs_human(t) or t.name in self._session_allow.get(session_id, set()):
            return Decision.AUTO
        loop = asyncio.get_running_loop()
        pending = PendingApproval(
            uuid.uuid4().hex[:10],
            t.name,
            args,
            t.risk.name.lower(),
            session_id,
            loop.create_future(),
        )
        self._pending[pending.id] = pending
        payload = {k: v for k, v in pending.public().items() if k != "session_id"}
        self.bus.emit("approval.requested", run_id=run_id, session_id=session_id, **payload)
        try:
            approved, always = await asyncio.wait_for(pending.future, self.timeout_s)
        except TimeoutError:
            decision = Decision.TIMEOUT
        else:
            if approved and always:
                self._session_allow.setdefault(session_id, set()).add(t.name)
            decision = Decision.APPROVED if approved else Decision.DENIED
        finally:
            self._pending.pop(pending.id, None)
        self.bus.emit(
            "approval.resolved",
            run_id=run_id,
            session_id=session_id,
            id=pending.id,
            tool=t.name,
            decision=decision.value,
        )
        return decision

    def resolve(
        self,
        approval_id: str,
        approved: bool,
        always: bool = False,
        session_id: str | None = None,
    ) -> bool:
        """Answer a pending approval. With ``session_id`` only that session's requests match."""
        pending = self._pending.get(approval_id)
        if pending is None or pending.future.done():
            return False
        if session_id is not None and pending.session_id != session_id:
            return False
        pending.future.set_result((approved, always))
        return True

    def pending(self) -> list[dict[str, Any]]:
        return [p.public() for p in self._pending.values()]
