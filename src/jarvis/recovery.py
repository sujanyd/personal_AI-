"""Failure detection, classification, circuit breakers, checkpoints, and rollback."""

from __future__ import annotations

import time
import uuid
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from jarvis.events import EventBus

CompensationAction = Callable[[], Awaitable[None]]


class FailureKind(StrEnum):
    TOOL_FAILURE = "tool_failure"
    MODEL_FAILURE = "model_failure"
    TIMEOUT = "timeout"
    MALFORMED_OUTPUT = "malformed_output"
    INCOMPLETE_TASK = "incomplete_task"
    CONFLICTING_RESULTS = "conflicting_results"
    REPEATED_FAILURE = "repeated_failure"
    EXTERNAL_SIDE_EFFECT = "external_side_effect"


class RecoveryAction(StrEnum):
    RETRY = "retry"
    ROLLBACK = "rollback"
    COMPENSATE = "compensate"
    ESCALATE = "escalate"


class RetryPolicy(BaseModel):
    max_retries: int = Field(default=2, ge=0, le=10)
    base_delay_s: float = Field(default=0.25, ge=0.0)
    max_delay_s: float = Field(default=5.0, ge=0.0)

    def delay_for(self, attempt: int) -> float:
        return min(self.base_delay_s * (2**attempt), self.max_delay_s)


class CircuitBreaker:
    def __init__(self, *, failure_threshold: int = 3, cooldown_s: float = 30.0) -> None:
        self.failure_threshold = failure_threshold
        self.cooldown_s = cooldown_s
        self._failures: dict[str, int] = {}
        self._opened_at: dict[str, float] = {}

    def record_failure(self, key: str) -> None:
        self._failures[key] = self._failures.get(key, 0) + 1
        if self._failures[key] >= self.failure_threshold:
            self._opened_at[key] = time.time()

    def record_success(self, key: str) -> None:
        self._failures.pop(key, None)
        self._opened_at.pop(key, None)

    def is_open(self, key: str) -> bool:
        opened = self._opened_at.get(key)
        if opened is None:
            return False
        if time.time() - opened >= self.cooldown_s:
            self.record_success(key)
            return False
        return True


class FailureDiagnosis(BaseModel):
    kind: FailureKind
    recoverable: bool
    escalate_to_user: bool
    action: RecoveryAction
    detail: str


class RecoveryAuditEntry(BaseModel):
    id: str = Field(default_factory=lambda: f"rec-{uuid.uuid4().hex[:10]}")
    workflow_id: str
    task_id: str
    kind: FailureKind
    action: RecoveryAction
    detail: str
    ts: float = Field(default_factory=time.time)


class RecoveryManager:
    def __init__(
        self,
        bus: EventBus | None = None,
        retry_policy: RetryPolicy | None = None,
        breaker: CircuitBreaker | None = None,
    ) -> None:
        self.bus = bus
        self.retry_policy = retry_policy or RetryPolicy()
        self.breaker = breaker or CircuitBreaker()
        self._checkpoints: dict[tuple[str, str], dict[str, Any]] = {}
        self._compensations: dict[str, list[tuple[str, CompensationAction]]] = {}
        self._executed_side_effects: set[str] = set()
        self._audit: list[RecoveryAuditEntry] = []

    def save_checkpoint(self, workflow_id: str, task_id: str, state: dict[str, Any]) -> None:
        self._checkpoints[(workflow_id, task_id)] = dict(state)

    def latest_checkpoint(self, workflow_id: str, task_id: str) -> dict[str, Any] | None:
        return self._checkpoints.get((workflow_id, task_id))

    def register_compensation(
        self, workflow_id: str, task_id: str, action: CompensationAction
    ) -> None:
        self._compensations.setdefault(workflow_id, []).append((task_id, action))

    async def rollback_workflow(self, workflow_id: str) -> list[str]:
        """Run compensating actions in reverse order for reversible workflows."""
        rolled_back: list[str] = []
        actions = self._compensations.get(workflow_id, [])
        for task_id, action in reversed(actions):
            await action()
            rolled_back.append(task_id)
            self._record_audit(
                workflow_id,
                task_id,
                FailureKind.TOOL_FAILURE,
                RecoveryAction.COMPENSATE,
                "rolled back",
            )
        self._compensations.pop(workflow_id, None)
        return rolled_back

    def record_side_effect(self, idempotency_key: str) -> None:
        self._executed_side_effects.add(idempotency_key)

    def has_side_effect(self, idempotency_key: str) -> bool:
        return idempotency_key in self._executed_side_effects

    def diagnose(
        self,
        *,
        workflow_id: str,
        task_id: str,
        kind: FailureKind,
        detail: str,
        retries: int = 0,
        irreversible: bool = False,
        idempotency_key: str | None = None,
    ) -> FailureDiagnosis:
        # Never automatically repeat irreversible external actions without verification
        if irreversible and (not idempotency_key or self.has_side_effect(idempotency_key)):
            diag = FailureDiagnosis(
                kind=FailureKind.EXTERNAL_SIDE_EFFECT,
                recoverable=False,
                escalate_to_user=True,
                action=RecoveryAction.ESCALATE,
                detail=f"Irreversible action requires user verification: {detail}",
            )
        elif kind in {FailureKind.CONFLICTING_RESULTS, FailureKind.REPEATED_FAILURE}:
            diag = FailureDiagnosis(
                kind=kind,
                recoverable=False,
                escalate_to_user=True,
                action=RecoveryAction.ESCALATE,
                detail=detail,
            )
        elif retries >= self.retry_policy.max_retries:
            diag = FailureDiagnosis(
                kind=FailureKind.REPEATED_FAILURE,
                recoverable=False,
                escalate_to_user=True,
                action=RecoveryAction.ESCALATE,
                detail=f"Max retries ({self.retry_policy.max_retries}) exhausted: {detail}",
            )
        else:
            diag = FailureDiagnosis(
                kind=kind,
                recoverable=True,
                escalate_to_user=False,
                action=RecoveryAction.RETRY,
                detail=detail,
            )

        self._record_audit(workflow_id, task_id, diag.kind, diag.action, diag.detail)
        if diag.escalate_to_user and self.bus is not None:
            self.bus.emit(
                "notice",
                workflow_id=workflow_id,
                task_id=task_id,
                message=f"Escalation needed: {diag.detail}",
            )
        return diag

    def _record_audit(
        self,
        workflow_id: str,
        task_id: str,
        kind: FailureKind,
        action: RecoveryAction,
        detail: str,
    ) -> None:
        self._audit.append(
            RecoveryAuditEntry(
                workflow_id=workflow_id,
                task_id=task_id,
                kind=kind,
                action=action,
                detail=detail,
            )
        )

    def audit_log(self, workflow_id: str | None = None) -> list[RecoveryAuditEntry]:
        if workflow_id is None:
            return list(self._audit)
        return [e for e in self._audit if e.workflow_id == workflow_id]
