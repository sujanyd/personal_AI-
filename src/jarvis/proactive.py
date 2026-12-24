"""Proactive intelligence: monitored sources, quiet hours, proposals, and gated execution."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum

from pydantic import BaseModel, Field

from jarvis.events import EventBus
from jarvis.execution.models import PersistentTask
from jarvis.orchestration.models import TaskStatus


class ProposalKind(StrEnum):
    UNFINISHED_TASK = "unfinished_task"
    APPROACHING_DEADLINE = "approaching_deadline"
    OPPORTUNITY = "opportunity"
    ROUTINE_SUGGESTION = "routine_suggestion"
    PROBLEM = "problem"


class QuietHours(BaseModel):
    start_hour: int = Field(default=22, ge=0, le=23)
    end_hour: int = Field(default=7, ge=0, le=23)

    def is_quiet(self, hour: int) -> bool:
        if self.start_hour <= self.end_hour:
            return self.start_hour <= hour < self.end_hour
        return hour >= self.start_hour or hour < self.end_hour


class MonitoringRule(BaseModel):
    id: str = Field(default_factory=lambda: f"mon-{uuid.uuid4().hex[:8]}")
    source: str
    approved: bool = False
    enabled: bool = True


class ProactiveProposal(BaseModel):
    id: str = Field(default_factory=lambda: f"prop-{uuid.uuid4().hex[:8]}")
    kind: ProposalKind
    title: str
    suggested_action: str
    risk: str = "safe"
    auto_execute_authorized: bool = False
    status: str = "pending"
    result: str | None = None
    created_at: float = Field(default_factory=time.time)


ActionRunner = Callable[[ProactiveProposal], Awaitable[str]]


class ProactiveEngine:
    def __init__(
        self,
        bus: EventBus | None = None,
        quiet_hours: QuietHours | None = None,
    ) -> None:
        self.bus = bus
        self.quiet_hours = quiet_hours or QuietHours()
        self._rules: dict[str, MonitoringRule] = {}
        self._proposals: dict[str, ProactiveProposal] = {}
        self._seen_keys: set[str] = set()

    def register_source(self, rule: MonitoringRule) -> MonitoringRule:
        self._rules[rule.id] = rule
        return rule

    def set_source_enabled(self, rule_id: str, enabled: bool) -> MonitoringRule:
        rule = self._rules[rule_id]
        rule.enabled = enabled
        return rule

    def list_sources(self) -> list[MonitoringRule]:
        return list(self._rules.values())

    def scan_tasks(
        self,
        tasks: list[PersistentTask],
        *,
        local_hour: int = 12,
    ) -> list[ProactiveProposal]:
        """Scan approved, enabled sources for unfinished tasks without spamming."""
        active_sources = {r.source for r in self._rules.values() if r.approved and r.enabled}
        if "tasks" not in active_sources:
            return []

        created: list[ProactiveProposal] = []
        quiet = self.quiet_hours.is_quiet(local_hour)
        for task in tasks:
            if task.status in {TaskStatus.PENDING, TaskStatus.READY}:
                key = f"unfinished:{task.id}"
                if key in self._seen_keys:
                    continue
                self._seen_keys.add(key)
                prop = ProactiveProposal(
                    kind=ProposalKind.UNFINISHED_TASK,
                    title=f"Unfinished task: {task.title}",
                    suggested_action=f"Resume task {task.id}",
                    risk="safe",
                    status="pending" if quiet else "notified",
                )
                self._proposals[prop.id] = prop
                created.append(prop)
                if not quiet and self.bus is not None:
                    self.bus.emit("notice", proposal_id=prop.id, message=prop.title)
        return created

    async def execute_proposal(
        self,
        proposal_id: str,
        runner: ActionRunner,
        *,
        user_approved: bool = False,
    ) -> ProactiveProposal:
        prop = self._proposals[proposal_id]
        can_auto = prop.risk == "safe" and prop.auto_execute_authorized
        if not can_auto and not user_approved:
            raise PermissionError(f"Proposal {prop.id!r} (risk={prop.risk}) requires user approval")
        prop.result = await runner(prop)
        prop.status = "executed"
        return prop
