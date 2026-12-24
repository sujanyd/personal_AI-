"""Intelligent task prioritization combining user priorities with autonomous scheduling."""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from jarvis.agents import AgentConfig, AgentRegistry
from jarvis.execution.models import PersistentTask
from jarvis.orchestration.models import TaskStatus


class PriorityMetadata(BaseModel):
    user_priority: int = Field(default=5, ge=1, le=20)
    user_override: bool = False
    importance: int = Field(default=5, ge=1, le=10)
    deadline_ts: float | None = None
    estimated_effort_s: float = Field(default=30.0, gt=0.0)
    suggested_priority: int | None = None
    suggestion_reason: str = ""


class PriorityDecision(BaseModel):
    task_id: str
    score: float
    blocked: bool = False
    urgent: bool = False
    conflict_with: str | None = None
    explanation: str


class IntelligentPrioritizer:
    def __init__(self, *, aging_rate_per_min: float = 0.5) -> None:
        self.aging_rate_per_min = aging_rate_per_min
        self._meta: dict[str, PriorityMetadata] = {}

    def set_user_priority(
        self, task_id: str, priority: int, *, override: bool = False
    ) -> PriorityMetadata:
        meta = self._meta.setdefault(task_id, PriorityMetadata())
        meta.user_priority = max(1, min(20, priority))
        meta.user_override = override
        return meta

    def set_metadata(self, task_id: str, meta: PriorityMetadata) -> None:
        self._meta[task_id] = meta

    def suggest_priority(self, task_id: str, suggested: int, reason: str) -> PriorityMetadata:
        meta = self._meta.setdefault(task_id, PriorityMetadata())
        meta.suggested_priority = max(1, min(20, suggested))
        meta.suggestion_reason = reason
        return meta

    def score_task(
        self,
        task: PersistentTask,
        *,
        all_tasks: dict[str, PersistentTask],
        active_resources: set[str] | None = None,
        now: float | None = None,
    ) -> PriorityDecision:
        now = now if now is not None else time.time()
        meta = self._meta.get(task.id, PriorityMetadata(user_priority=task.priority))
        reasons: list[str] = []

        # Dependency check
        blocked = any(
            (dep := all_tasks.get(d)) is None or dep.status != TaskStatus.COMPLETED
            for d in task.dependencies
        )
        if blocked:
            reasons.append("blocked by unmet dependencies")

        # Resource conflict check
        conflict = None
        if task.resource_key and active_resources and task.resource_key in active_resources:
            conflict = task.resource_key
            reasons.append(f"resource conflict on {conflict!r}")

        if meta.user_override:
            score = float(meta.user_priority * 100)
            reasons.append(f"user override priority={meta.user_priority}")
            return PriorityDecision(
                task_id=task.id,
                score=score,
                blocked=blocked,
                urgent=False,
                conflict_with=conflict,
                explanation="; ".join(reasons),
            )

        base = float(meta.user_priority * 10 + meta.importance * 3)
        urgent = False
        if meta.deadline_ts is not None:
            remaining = meta.deadline_ts - now
            if remaining <= 0:
                base += 100.0
                urgent = True
                reasons.append("overdue deadline (+100)")
            elif remaining < 300:
                base += 50.0
                urgent = True
                reasons.append("urgent deadline <5m (+50)")

        if meta.suggested_priority is not None:
            delta = (meta.suggested_priority - meta.user_priority) * 2.0
            base += delta
            reasons.append(f"agent suggestion ({meta.suggestion_reason or 'adjusted'})")

        # Anti-starvation aging
        age_min = max(0.0, (now - task.created_at) / 60.0)
        aging = age_min * self.aging_rate_per_min
        base += aging
        if aging >= 1.0:
            reasons.append(f"anti-starvation aging (+{aging:.1f})")

        # Retry penalty
        if task.retries > 0:
            base -= task.retries * 3.0
            reasons.append(f"retry penalty (-{task.retries * 3})")

        if not reasons:
            reasons.append(f"standard score (user={meta.user_priority}, imp={meta.importance})")

        return PriorityDecision(
            task_id=task.id,
            score=base,
            blocked=blocked,
            urgent=urgent,
            conflict_with=conflict,
            explanation="; ".join(reasons),
        )

    def rank(
        self,
        tasks: list[PersistentTask],
        *,
        active_resources: set[str] | None = None,
        now: float | None = None,
    ) -> list[tuple[PersistentTask, PriorityDecision]]:
        by_id = {t.id: t for t in tasks}
        scored = [
            (
                t,
                self.score_task(t, all_tasks=by_id, active_resources=active_resources, now=now),
            )
            for t in tasks
        ]
        scored.sort(key=lambda pair: (pair[1].blocked, bool(pair[1].conflict_with), -pair[1].score))
        return scored

    def allocate_agent(
        self,
        capability: str,
        registry: AgentRegistry,
        workloads: dict[str, int],
    ) -> AgentConfig | None:
        """Pick the least-loaded active agent with matching capability (avoids new agents)."""
        candidates = registry.find_by_capability(capability, active_only=True)
        if not candidates:
            candidates = registry.list(active_only=True)
        if not candidates:
            return None
        return min(candidates, key=lambda a: workloads.get(a.id, 0))
