"""Multi-agent orchestration engine: DAG execution, retries, validation, and aggregation."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from typing import Any

from jarvis.agents import AgentConfig, AgentRegistry, AgentResult, AgentStatus
from jarvis.events import EventBus
from jarvis.orchestration.models import TaskSpec, TaskStatus, Workflow, WorkflowStatus
from jarvis.orchestration.planner import ObjectivePlanner

AgentExecutor = Callable[[AgentConfig, TaskSpec, dict[str, Any]], Awaitable[AgentResult]]


async def _default_executor(
    agent: AgentConfig, task: TaskSpec, context: dict[str, Any]
) -> AgentResult:
    obj = context.get("objective", "")
    return AgentResult(ok=True, output=f"[{agent.name}] Completed {task.title} for: {obj}")


class OrchestrationEngine:
    def __init__(
        self,
        registry: AgentRegistry,
        bus: EventBus | None = None,
        executor: AgentExecutor | None = None,
        planner: ObjectivePlanner | None = None,
    ) -> None:
        self.registry = registry
        self.bus = bus
        self.executor = executor or _default_executor
        self.planner = planner or ObjectivePlanner(registry)
        self._workflows: dict[str, Workflow] = {}

    def get_workflow(self, workflow_id: str) -> Workflow | None:
        return self._workflows.get(workflow_id)

    def plan(self, objective: str) -> Workflow:
        wf = self.planner.plan(objective)
        self._workflows[wf.id] = wf
        return wf

    def provide_clarification(self, workflow_id: str, answer: str) -> Workflow:
        wf = self._workflows[workflow_id]
        enriched = f"{wf.objective} ({answer.strip()})"
        new_wf = self.planner.plan(enriched)
        new_wf.id = wf.id
        self._workflows[wf.id] = new_wf
        return new_wf

    def pause(self, workflow_id: str) -> Workflow:
        wf = self._workflows[workflow_id]
        if wf.status == WorkflowStatus.RUNNING:
            wf.status = WorkflowStatus.PAUSED
            wf.updated_at = time.time()
        return wf

    async def resume(self, workflow_id: str) -> Workflow:
        wf = self._workflows[workflow_id]
        if wf.status == WorkflowStatus.PAUSED:
            wf.status = WorkflowStatus.RUNNING
            wf.updated_at = time.time()
        return await self.run(workflow_id)

    def cancel_task(self, workflow_id: str, task_id: str) -> TaskSpec:
        wf = self._workflows[workflow_id]
        task = wf.get_task(task_id)
        if task is None:
            raise KeyError(task_id)
        task.status = TaskStatus.CANCELLED
        task.updated_at = time.time()
        return task

    def cancel_workflow(self, workflow_id: str) -> Workflow:
        wf = self._workflows[workflow_id]
        wf.status = WorkflowStatus.CANCELLED
        for task in wf.tasks:
            if task.status not in {TaskStatus.COMPLETED, TaskStatus.FAILED}:
                task.status = TaskStatus.CANCELLED
                task.updated_at = time.time()
        wf.updated_at = time.time()
        return wf

    def _dependencies_met(self, wf: Workflow, task: TaskSpec) -> bool:
        for dep_id in task.dependencies:
            dep = wf.get_task(dep_id)
            if dep is None or dep.status != TaskStatus.COMPLETED:
                return False
        return True

    def _emit(self, type_: Any, **data: Any) -> None:
        if self.bus is not None:
            self.bus.emit(type_, **data)

    async def run(self, workflow_id: str) -> Workflow:
        wf = self._workflows[workflow_id]
        if wf.status in {
            WorkflowStatus.WAITING_CLARIFICATION,
            WorkflowStatus.CANCELLED,
            WorkflowStatus.PAUSED,
        }:
            return wf

        wf.status = WorkflowStatus.RUNNING
        wf.updated_at = time.time()
        self._emit("workflow.started", workflow_id=wf.id, objective=wf.objective)

        while True:
            if wf.status in {WorkflowStatus.PAUSED, WorkflowStatus.CANCELLED}:
                return wf

            runnable = [
                t
                for t in wf.tasks
                if t.status in {TaskStatus.PENDING, TaskStatus.ASSIGNED, TaskStatus.READY}
                and self._dependencies_met(wf, t)
            ]
            if not runnable:
                break

            for task in runnable:
                if wf.status in {WorkflowStatus.PAUSED, WorkflowStatus.CANCELLED}:
                    return wf
                await self._execute_task(wf, task)

        missing = [t for t in wf.tasks if t.status == TaskStatus.COMPLETED and not t.output]
        failed = [t for t in wf.tasks if t.status == TaskStatus.FAILED]
        if failed or missing:
            wf.status = WorkflowStatus.FAILED
        elif wf.status != WorkflowStatus.CANCELLED:
            wf.status = WorkflowStatus.COMPLETED
            wf.final_output = self._aggregate(wf)

        wf.updated_at = time.time()
        self._emit("workflow.finished", workflow_id=wf.id, status=wf.status.value)
        return wf

    async def _execute_task(self, wf: Workflow, task: TaskSpec) -> None:
        agent = (
            self.registry.get(task.assigned_agent_id)
            if task.assigned_agent_id
            else self.planner.select_agent(task.required_capability)
        )
        if agent is None:
            task.status = TaskStatus.FAILED
            task.error = f"No active agent available for {task.required_capability!r}"
            self._emit("task.failed", workflow_id=wf.id, task_id=task.id, error=task.error)
            return

        task.assigned_agent_id = agent.id
        self._emit("task.assigned", workflow_id=wf.id, task_id=task.id, agent_id=agent.id)

        dep_outputs = {
            dep_id: (dep.output if (dep := wf.get_task(dep_id)) is not None else None)
            for dep_id in task.dependencies
        }
        context = {
            "objective": wf.objective,
            "workflow_id": wf.id,
            "dependency_outputs": dep_outputs,
        }

        while task.retries <= task.max_retries:
            task.status = TaskStatus.RUNNING
            task.updated_at = time.time()
            self.registry.transition_status(agent.id, AgentStatus.RUNNING, detail=task.title)
            try:
                result = await self.executor(agent, task, context)
            except Exception as exc:
                result = AgentResult(ok=False, output="", error=str(exc))

            if result.ok and result.output.strip():
                task.output = result.output.strip()
                task.status = TaskStatus.COMPLETED
                task.error = None
                task.updated_at = time.time()
                self.registry.transition_status(agent.id, AgentStatus.IDLE, detail=task.title)
                self._emit("task.completed", workflow_id=wf.id, task_id=task.id, agent_id=agent.id)
                return

            task.retries += 1
            task.error = result.error or "Missing or empty output"

        task.status = TaskStatus.FAILED
        task.updated_at = time.time()
        self.registry.transition_status(agent.id, AgentStatus.FAILED, detail=task.error or "")
        self._emit("task.failed", workflow_id=wf.id, task_id=task.id, error=task.error)

    def _aggregate(self, wf: Workflow) -> str:
        sections = [f"Objective: {wf.objective}"]
        for task in wf.tasks:
            if task.status == TaskStatus.COMPLETED and task.output:
                sections.append(f"- {task.title}: {task.output}")
        return "\n".join(sections)
