"""Task and workflow models for the J.A.R.V.I.S. orchestration engine."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class TaskStatus(StrEnum):
    PENDING = "pending"
    READY = "ready"
    ASSIGNED = "assigned"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    WAITING_CLARIFICATION = "waiting_clarification"


class WorkflowStatus(StrEnum):
    CREATED = "created"
    PLANNING = "planning"
    RUNNING = "running"
    PAUSED = "paused"
    WAITING_CLARIFICATION = "waiting_clarification"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class TaskSpec(BaseModel):
    id: str = Field(default_factory=lambda: f"task-{uuid.uuid4().hex[:8]}")
    title: str
    description: str
    required_capability: str
    assigned_agent_id: str | None = None
    inputs: dict[str, Any] = Field(default_factory=dict)
    expected_output: str = "Non-empty result addressing the task description"
    dependencies: list[str] = Field(default_factory=list)
    status: TaskStatus = TaskStatus.PENDING
    retries: int = 0
    max_retries: int = Field(default=2, ge=0, le=5)
    output: str | None = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


class Workflow(BaseModel):
    id: str = Field(default_factory=lambda: f"wf-{uuid.uuid4().hex[:8]}")
    objective: str
    status: WorkflowStatus = WorkflowStatus.CREATED
    tasks: list[TaskSpec] = Field(default_factory=list)
    clarification_question: str | None = None
    final_output: str | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)

    def get_task(self, task_id: str) -> TaskSpec | None:
        return next((t for t in self.tasks if t.id == task_id), None)
