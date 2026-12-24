"""Tests for proactive intelligence, quiet hours, and gated execution."""

from __future__ import annotations

import pytest

from jarvis.events import EventBus
from jarvis.execution.models import PersistentTask
from jarvis.orchestration.models import TaskStatus
from jarvis.proactive import MonitoringRule, ProactiveEngine, ProactiveProposal, QuietHours


async def test_proactive_unfinished_task_detection_quiet_hours_and_execution():
    bus = EventBus()
    engine = ProactiveEngine(bus=bus, quiet_hours=QuietHours(start_hour=22, end_hour=7))

    # Unapproved source is not scanned
    engine.register_source(MonitoringRule(id="r-unapproved", source="tasks", approved=False))
    t1 = PersistentTask(
        id="t-1", workflow_id="wf-1", title="Finish report", agent_id="a1", status=TaskStatus.READY
    )
    assert engine.scan_tasks([t1], local_hour=14) == []

    # Approve source
    engine.register_source(MonitoringRule(id="r-tasks", source="tasks", approved=True))

    # During quiet hours: detected, but status stays "pending" (no notification)
    props = engine.scan_tasks([t1], local_hour=23)
    assert len(props) == 1
    assert props[0].status == "pending"

    # Duplicate scan does not spam
    assert engine.scan_tasks([t1], local_hour=14) == []

    # Execution requires authorization
    async def runner(p: ProactiveProposal) -> str:
        return f"ran:{p.id}"

    with pytest.raises(PermissionError):
        await engine.execute_proposal(props[0].id, runner, user_approved=False)

    executed = await engine.execute_proposal(props[0].id, runner, user_approved=True)
    assert executed.status == "executed"
    assert executed.result == f"ran:{props[0].id}"
