"""Models for persistent, priority-scheduled, resource-locked task execution."""

from __future__ import annotations

import time
import uuid
from enum import IntEnum
from typing import Any

from pydantic import BaseModel, Field

from jarvis.orchestration.models import TaskStatus


class TaskPriority(IntEnum):
    LOW = 1
    NORMAL = 5
    HIGH = 10
    CRITICAL = 20


class ExecutionConfig(BaseModel):
    max_concurrent_tasks: int = Field(default=4, ge=1, le=64)
    default_timeout_s: float = Field(default=30.0, gt=0.0)
    max_retries: int = Field(default=2, ge=0, le=10)
    worker_id: str = Field(default_factory=lambda: f"worker-{uuid.uuid4().hex[:8]}")


class PersistentTask(BaseModel):
    id: str = Field(default_factory=lambda: f"ptask-{uuid.uuid4().hex[:8]}")
    workflow_id: str
    title: str
    agent_id: str
    priority: int = TaskPriority.NORMAL
    dependencies: list[str] = Field(default_factory=list)
    resource_key: str | None = None
    idempotency_key: str | None = None
    side_effecting: bool = False
    status: TaskStatus = TaskStatus.PENDING
    progress: float = Field(default=0.0, ge=0.0, le=1.0)
    checkpoint: dict[str, Any] = Field(default_factory=dict)
    output: str | None = None
    error: str | None = None
    retries: int = 0
    max_retries: int = 2
    timeout_s: float = 30.0
    locked_by: str | None = None
    logs: list[str] = Field(default_factory=list)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
