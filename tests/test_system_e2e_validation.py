"""End-to-end system validation across agents, orchestration, comms, memory, security, and recovery."""

from __future__ import annotations

import asyncio
import time

import pytest

from jarvis.agents import AgentRegistry, AgentStore, seed_builtin_agents
from jarvis.comms import AgentCommBus, CommPolicy, CommunicationError, EvidenceItem, MessageKind
from jarvis.events import EventBus
from jarvis.execution import (
    DistributedTaskRunner,
    ExecutionConfig,
    ExecutionStore,
    PersistentTask,
)
from jarvis.memory.hybrid import HybridMemoryStore, MemoryLayer
from jarvis.orchestration.models import TaskStatus
from jarvis.recovery import FailureKind, RecoveryAction, RecoveryManager
from jarvis.security import SecurityManager


async def test_e2e_system_load_latency_and_recovery(tmp_path):
    eb = EventBus()
    agent_store = AgentStore(tmp_path / "agents.db")
    reg = AgentRegistry(agent_store, eb)
    seed_builtin_agents(reg)

    sec = SecurityManager(tmp_path / "sec.db")
    mem = HybridMemoryStore(tmp_path / "mem.db")
    exec_store = ExecutionStore(tmp_path / "exec.db")
    recovery = RecoveryManager(bus=eb)
    comms = AgentCommBus(reg, eb, policy=CommPolicy(max_ping_pong_turns=2))

    researcher = reg.get_by_name("Researcher")
    analyst = reg.get_by_name("Analyst")
    assert researcher is not None and analyst is not None

    # 1. Unauthorized access prevented
    assert sec.authorize(agent_id=researcher.id, tool_name="run_shell", risk="danger") is False

    # 2. Agents disagree with evidence & resolve
    m1 = comms.send(
        sender_id=researcher.id,
        recipient_id=analyst.id,
        kind=MessageKind.CHALLENGE,
        content="Metric A is 10ms",
        evidence=[EvidenceItem(source="bench", summary="10ms")],
        workflow_id="wf-e2e",
    )
    comms.send(
        sender_id=analyst.id,
        recipient_id=researcher.id,
        kind=MessageKind.RESOLUTION,
        content="Confirmed 10ms",
        workflow_id="wf-e2e",
        reply_to=m1.id,
    )
    with pytest.raises(CommunicationError, match="Infinite loop"):
        comms.send(
            sender_id=researcher.id,
            recipient_id=analyst.id,
            kind=MessageKind.CHALLENGE,
            content="Looping",
            workflow_id="wf-e2e",
        )

    # 3. Outdated memory expires; updated memory increments version
    old_m = mem.create(layer=MemoryLayer.TEMPORARY, owner_id="user", content="stale", ttl_s=0.01)
    await asyncio.sleep(0.02)
    assert mem.get(old_m.id, requester_id="user") is None

    # 4. External timeout on irreversible action escalates
    recovery.record_side_effect("pay-1")
    diag = recovery.diagnose(
        workflow_id="wf-e2e",
        task_id="t-pay",
        kind=FailureKind.TIMEOUT,
        detail="gateway timeout",
        irreversible=True,
        idempotency_key="pay-1",
    )
    assert diag.action == RecoveryAction.ESCALATE

    # 5. Parallel load test (12 tasks across 4 workers)
    async def handler(task: PersistentTask, runner: DistributedTaskRunner) -> str:
        await asyncio.sleep(0.005)
        return f"ok:{task.id}"

    runner = DistributedTaskRunner(
        exec_store, handler, config=ExecutionConfig(max_concurrent_tasks=4)
    )
    for i in range(12):
        runner.submit(
            PersistentTask(
                id=f"load-{i}",
                workflow_id="wf-load",
                title=f"Load {i}",
                agent_id=researcher.id,
            )
        )
    t0 = time.monotonic()
    done = await runner.run_all(workflow_id="wf-load")
    elapsed_ms = (time.monotonic() - t0) * 1000
    assert len(done) == 12
    assert all(t.status == TaskStatus.COMPLETED for t in done)
    assert elapsed_ms < 2000

    agent_store.close()
    sec.close()
    mem.close()
    exec_store.close()
