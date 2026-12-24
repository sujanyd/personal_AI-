"""Parallel, dependency-aware, resource-locked task runner with restart recovery."""

from __future__ import annotations

import asyncio
import time
from collections.abc import Awaitable, Callable
from typing import Any

from jarvis.execution.models import ExecutionConfig, PersistentTask
from jarvis.execution.store import ExecutionStore
from jarvis.orchestration.models import TaskStatus

TaskHandler = Callable[[PersistentTask, "DistributedTaskRunner"], Awaitable[str]]
OutputVerifier = Callable[[PersistentTask, str], bool]


def default_verifier(task: PersistentTask, output: str) -> bool:
    """Verify output is non-empty; never blindly trust a success return."""
    return bool(output and output.strip())


class DistributedTaskRunner:
    def __init__(
        self,
        store: ExecutionStore,
        handler: TaskHandler,
        *,
        config: ExecutionConfig | None = None,
        verifier: OutputVerifier | None = None,
    ) -> None:
        self.store = store
        self.handler = handler
        self.config = config or ExecutionConfig()
        self.verifier = verifier or default_verifier
        self._sem = asyncio.Semaphore(self.config.max_concurrent_tasks)
        self._active_resources: set[str] = set()
        self._paused_tasks: set[str] = set()
        self._running_futures: dict[str, asyncio.Task[None]] = {}

    def submit(self, task: PersistentTask) -> PersistentTask:
        self.store.save(task)
        return task

    def recover_on_startup(self) -> int:
        return self.store.recover_interrupted()

    def agent_workload(self, agent_id: str) -> int:
        return sum(
            1
            for t in self.store.list_tasks()
            if t.agent_id == agent_id and t.status in {TaskStatus.RUNNING, TaskStatus.ASSIGNED}
        )

    def checkpoint(self, task_id: str, data: dict[str, Any], progress: float | None = None) -> None:
        task = self.store.get(task_id)
        if task is None:
            return
        task.checkpoint.update(data)
        if progress is not None:
            task.progress = max(0.0, min(1.0, progress))
        task.logs.append(f"checkpoint progress={task.progress:.2f}")
        task.updated_at = time.time()
        self.store.save(task)

    def pause(self, task_id: str) -> None:
        self._paused_tasks.add(task_id)
        if (task := self.store.get(task_id)) is not None:
            task.status = TaskStatus.PENDING
            task.logs.append("paused")
            task.updated_at = time.time()
            self.store.save(task)

    def resume(self, task_id: str) -> None:
        self._paused_tasks.discard(task_id)
        if (task := self.store.get(task_id)) is not None and task.status == TaskStatus.PENDING:
            task.status = TaskStatus.READY
            task.logs.append("resumed")
            task.updated_at = time.time()
            self.store.save(task)

    def cancel(self, task_id: str) -> None:
        if (fut := self._running_futures.get(task_id)) is not None:
            fut.cancel()
        if (task := self.store.get(task_id)) is not None:
            task.status = TaskStatus.CANCELLED
            task.logs.append("cancelled")
            task.updated_at = time.time()
            self.store.save(task)

    def _dependencies_met(self, task: PersistentTask) -> bool:
        for dep_id in task.dependencies:
            dep = self.store.get(dep_id)
            if dep is None or dep.status != TaskStatus.COMPLETED:
                return False
        return True

    def _can_retry(self, task: PersistentTask) -> bool:
        if task.retries >= task.max_retries:
            return False
        # Safe retry: side-effecting tasks only auto-retry when an idempotency_key is set.
        return not (task.side_effecting and not task.idempotency_key)

    async def _run_one(self, task: PersistentTask) -> None:
        if task.resource_key:
            self._active_resources.add(task.resource_key)
        try:
            async with self._sem:
                if not self.store.acquire_lock(task.id, self.config.worker_id):
                    return
                task.locked_by = self.config.worker_id
                task.status = TaskStatus.RUNNING
                task.logs.append(f"started by {self.config.worker_id}")
                task.updated_at = time.time()
                self.store.save(task)

                try:
                    output = await asyncio.wait_for(
                        self.handler(task, self), timeout=task.timeout_s
                    )
                    if not self.verifier(task, output):
                        raise ValueError("Output verification failed")
                    task = self.store.get(task.id) or task
                    task.output = output
                    task.progress = 1.0
                    task.status = TaskStatus.COMPLETED
                    task.error = None
                    task.logs.append("completed")
                except asyncio.CancelledError:
                    task = self.store.get(task.id) or task
                    task.status = TaskStatus.CANCELLED
                    task.logs.append("cancelled during execution")
                except Exception as exc:
                    task = self.store.get(task.id) or task
                    task.error = str(exc)
                    task.logs.append(f"error: {exc}")
                    if self._can_retry(task):
                        task.retries += 1
                        task.status = TaskStatus.READY
                        task.logs.append(f"scheduled retry {task.retries}/{task.max_retries}")
                    else:
                        task.status = TaskStatus.FAILED
                finally:
                    task.locked_by = None
                    task.updated_at = time.time()
                    self.store.save(task)
                    self.store.release_lock(task.id, self.config.worker_id)
        finally:
            if task.resource_key:
                self._active_resources.discard(task.resource_key)
            self._running_futures.pop(task.id, None)

    async def run_all(self, *, workflow_id: str | None = None) -> list[PersistentTask]:
        """Run all runnable tasks across workflows in parallel until none remain."""
        while True:
            tasks = self.store.list_tasks(workflow_id=workflow_id)
            runnable = [
                t
                for t in tasks
                if t.id not in self._paused_tasks
                and t.id not in self._running_futures
                and t.status in {TaskStatus.PENDING, TaskStatus.READY, TaskStatus.ASSIGNED}
                and self._dependencies_met(t)
                and (not t.resource_key or t.resource_key not in self._active_resources)
            ]
            if not runnable and not self._running_futures:
                break

            for task in runnable:
                if task.resource_key and task.resource_key in self._active_resources:
                    continue
                if task.resource_key:
                    self._active_resources.add(task.resource_key)
                self._running_futures[task.id] = asyncio.create_task(self._run_one(task))

            if self._running_futures:
                await asyncio.wait(
                    self._running_futures.values(), return_when=asyncio.FIRST_COMPLETED
                )
        return self.store.list_tasks(workflow_id=workflow_id)
