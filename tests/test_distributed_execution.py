"""Tests for distributed, persistent, resource-aware task execution."""

from __future__ import annotations

import asyncio

from jarvis.execution import (
    DistributedTaskRunner,
    ExecutionConfig,
    ExecutionStore,
    PersistentTask,
    TaskPriority,
)
from jarvis.orchestration.models import TaskStatus


async def test_parallel_workflows_and_resource_locking(tmp_path):
    store = ExecutionStore(tmp_path / "exec.db")
    active_same_resource = {"count": 0, "max": 0}

    async def handler(task: PersistentTask, runner: DistributedTaskRunner) -> str:
        if task.resource_key == "db-write":
            active_same_resource["count"] += 1
            active_same_resource["max"] = max(
                active_same_resource["max"], active_same_resource["count"]
            )
            await asyncio.sleep(0.02)
            active_same_resource["count"] -= 1
        runner.checkpoint(task.id, {"step": 1}, progress=0.5)
        return f"done:{task.id}"

    runner = DistributedTaskRunner(store, handler, config=ExecutionConfig(max_concurrent_tasks=4))
    runner.submit(
        PersistentTask(
            id="t1",
            workflow_id="wf-a",
            title="A1",
            agent_id="dev",
            resource_key="db-write",
            priority=TaskPriority.HIGH,
        )
    )
    runner.submit(
        PersistentTask(
            id="t2",
            workflow_id="wf-b",
            title="B1",
            agent_id="dev",
            resource_key="db-write",
            priority=TaskPriority.NORMAL,
        )
    )
    runner.submit(
        PersistentTask(
            id="t3",
            workflow_id="wf-a",
            title="A2",
            agent_id="tester",
            dependencies=["t1"],
        )
    )

    results = await runner.run_all()
    assert len(results) == 3
    assert all(t.status == TaskStatus.COMPLETED for t in results)
    assert active_same_resource["max"] == 1
    store.close()


async def test_restart_recovery_does_not_duplicate_completed_tasks(tmp_path):
    db_path = tmp_path / "recover.db"
    executed: list[str] = []

    async def handler(task: PersistentTask, runner: DistributedTaskRunner) -> str:
        executed.append(task.id)
        return f"ok:{task.id}"

    # Simulate pre-crash state: t_done is COMPLETED, t_crashed was RUNNING
    s1 = ExecutionStore(db_path)
    s1.save(
        PersistentTask(
            id="t_done",
            workflow_id="wf-1",
            title="Done",
            agent_id="a1",
            status=TaskStatus.COMPLETED,
            output="ok:t_done",
        )
    )
    s1.save(
        PersistentTask(
            id="t_crashed",
            workflow_id="wf-1",
            title="Crashed",
            agent_id="a1",
            status=TaskStatus.RUNNING,
            locked_by="dead-worker",
        )
    )
    s1.close()

    # Restart with new worker
    s2 = ExecutionStore(db_path)
    runner = DistributedTaskRunner(s2, handler)
    recovered = runner.recover_on_startup()
    assert recovered == 1

    await runner.run_all()
    assert executed == ["t_crashed"]
    assert s2.get("t_done").status == TaskStatus.COMPLETED
    assert s2.get("t_crashed").status == TaskStatus.COMPLETED
    s2.close()


async def test_safe_retry_and_output_verification(tmp_path):
    store = ExecutionStore(tmp_path / "retry.db")

    async def bad_handler(task: PersistentTask, runner: DistributedTaskRunner) -> str:
        return "   "  # fails output verification

    runner = DistributedTaskRunner(store, bad_handler)
    # Side-effecting without idempotency_key must NOT auto-retry
    runner.submit(
        PersistentTask(
            id="t_se",
            workflow_id="wf-r",
            title="Send Email",
            agent_id="a1",
            side_effecting=True,
            max_retries=3,
        )
    )
    await runner.run_all()
    t_se = store.get("t_se")
    assert t_se is not None
    assert t_se.status == TaskStatus.FAILED
    assert t_se.retries == 0
    store.close()
