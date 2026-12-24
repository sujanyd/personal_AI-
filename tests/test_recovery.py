"""Tests for failure detection, circuit breakers, checkpoints, and rollback."""

from __future__ import annotations

from jarvis.events import EventBus
from jarvis.recovery import (
    CircuitBreaker,
    FailureKind,
    RecoveryAction,
    RecoveryManager,
    RetryPolicy,
)


def test_circuit_breaker_opens_and_resets():
    cb = CircuitBreaker(failure_threshold=2, cooldown_s=0.0)
    assert cb.is_open("gemini") is False
    cb.record_failure("gemini")
    assert cb.is_open("gemini") is False
    cb.record_failure("gemini")
    # cooldown_s=0.0 resets immediately on check
    assert cb.is_open("gemini") is False

    cb2 = CircuitBreaker(failure_threshold=2, cooldown_s=60.0)
    cb2.record_failure("ddg")
    cb2.record_failure("ddg")
    assert cb2.is_open("ddg") is True
    cb2.record_success("ddg")
    assert cb2.is_open("ddg") is False


async def test_diagnose_escalation_checkpoints_and_rollback():
    bus = EventBus()
    rm = RecoveryManager(bus=bus, retry_policy=RetryPolicy(max_retries=2))

    # Recoverable timeout
    d1 = rm.diagnose(
        workflow_id="wf-1",
        task_id="t1",
        kind=FailureKind.TIMEOUT,
        detail="timed out after 30s",
        retries=0,
    )
    assert d1.recoverable is True
    assert d1.action == RecoveryAction.RETRY

    # Irreversible external action escalates instead of repeating
    rm.record_side_effect("email-123")
    d2 = rm.diagnose(
        workflow_id="wf-1",
        task_id="t2",
        kind=FailureKind.TOOL_FAILURE,
        detail="SMTP uncertain",
        irreversible=True,
        idempotency_key="email-123",
    )
    assert d2.recoverable is False
    assert d2.escalate_to_user is True
    assert d2.action == RecoveryAction.ESCALATE

    # Checkpoints & reverse-order compensating actions
    rm.save_checkpoint("wf-1", "t1", {"offset": 42})
    assert rm.latest_checkpoint("wf-1", "t1") == {"offset": 42}

    order: list[str] = []

    async def undo_1():
        order.append("undo_1")

    async def undo_2():
        order.append("undo_2")

    rm.register_compensation("wf-1", "t1", undo_1)
    rm.register_compensation("wf-1", "t2", undo_2)
    rolled = await rm.rollback_workflow("wf-1")
    assert rolled == ["t2", "t1"]
    assert order == ["undo_2", "undo_1"]
    assert len(rm.audit_log("wf-1")) == 4
