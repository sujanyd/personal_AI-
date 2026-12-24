"""Tests for the J.A.R.V.I.S. Multi-Agent Orchestration Engine."""

from __future__ import annotations

from jarvis.agents import (
    AgentConfig,
    AgentRegistry,
    AgentResult,
    AgentStore,
    seed_builtin_agents,
)
from jarvis.events import EventBus
from jarvis.orchestration import (
    OrchestrationEngine,
    TaskSpec,
    TaskStatus,
    WorkflowStatus,
)


def _setup(tmp_path, executor=None):
    store = AgentStore(tmp_path / "orch.db")
    bus = EventBus()
    reg = AgentRegistry(store, bus)
    seed_builtin_agents(reg)
    engine = OrchestrationEngine(reg, bus, executor=executor)
    return reg, bus, engine


async def test_multi_agent_decomposition_and_objective_preservation(tmp_path):
    _, _, engine = _setup(tmp_path)
    objective = "Research caching strategies, implement LRU cache, and test it"
    wf = engine.plan(objective)

    assert wf.objective == objective
    assert len(wf.tasks) >= 3
    assert wf.tasks[0].dependencies == []
    assert wf.tasks[1].dependencies == [wf.tasks[0].id]

    done = await engine.run(wf.id)
    assert done.status == WorkflowStatus.COMPLETED
    assert done.objective == objective
    assert done.final_output is not None
    assert objective in done.final_output
    assert all(t.status == TaskStatus.COMPLETED for t in done.tasks)


async def test_ambiguous_objective_requests_clarification(tmp_path):
    _, _, engine = _setup(tmp_path)
    wf = engine.plan("fix")
    assert wf.status == WorkflowStatus.WAITING_CLARIFICATION
    assert wf.clarification_question is not None

    clarified = engine.provide_clarification(wf.id, "the login timeout in auth.py and test it")
    assert clarified.status == WorkflowStatus.CREATED
    assert len(clarified.tasks) >= 1

    done = await engine.run(clarified.id)
    assert done.status == WorkflowStatus.COMPLETED


async def test_retry_on_failure_and_missing_output_detection(tmp_path):
    attempts = {"count": 0}

    async def flaky_executor(agent: AgentConfig, task: TaskSpec, context: dict):
        attempts["count"] += 1
        if attempts["count"] == 1:
            return AgentResult(ok=False, output="", error="transient error")
        if attempts["count"] == 2:
            return AgentResult(ok=True, output="   ")  # missing output
        return AgentResult(ok=True, output=f"[{agent.name}] succeeded on attempt 3")

    _, _, engine = _setup(tmp_path, executor=flaky_executor)
    wf = engine.plan("Research Python async patterns")
    done = await engine.run(wf.id)

    assert done.status == WorkflowStatus.COMPLETED
    assert done.tasks[0].retries == 2
    assert "succeeded on attempt 3" in (done.tasks[0].output or "")


async def test_task_cancellation_and_workflow_pause_resume(tmp_path):
    _, _, engine = _setup(tmp_path)
    wf = engine.plan("Research APIs and implement client")
    engine.cancel_task(wf.id, wf.tasks[1].id)
    assert wf.tasks[1].status == TaskStatus.CANCELLED

    wf.status = WorkflowStatus.RUNNING
    engine.pause(wf.id)
    assert wf.status == WorkflowStatus.PAUSED

    resumed = await engine.resume(wf.id)
    assert resumed.status == WorkflowStatus.COMPLETED
    assert resumed.tasks[0].status == TaskStatus.COMPLETED
    assert resumed.tasks[1].status == TaskStatus.CANCELLED
