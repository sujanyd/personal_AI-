"""Data models for J.A.R.V.I.S. multi-agent registry and lifecycle tracking."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from jarvis.config import ApprovalMode

_RISK_ORDER = {"safe": 0, "confirm": 1, "danger": 2}


class AgentStatus(StrEnum):
    CREATED = "created"
    IDLE = "idle"
    ASSIGNED = "assigned"
    RUNNING = "running"
    WAITING = "waiting"
    PAUSED = "paused"
    FAILED = "failed"
    COMPLETED = "completed"
    TERMINATED = "terminated"


class AgentKind(StrEnum):
    PERMANENT = "permanent"
    TEMPORARY = "temporary"
    DYNAMIC = "dynamic"


class ModelConfig(BaseModel):
    provider: str = "gemini"
    model: str = "gemini-3.5-flash-lite"
    fallback_models: list[str] = Field(
        default_factory=lambda: ["gemini-helium", "gemini-3.8-flash"]
    )
    effort: str = "medium"
    max_tokens: int = Field(default=16000, ge=256, le=200000)


class MemoryAccess(BaseModel):
    shared_read: bool = True
    shared_write: bool = False
    private_namespace: str | None = None
    max_recall_items: int = Field(default=10, ge=0, le=100)


class PermissionBoundary(BaseModel):
    approval_mode: ApprovalMode = ApprovalMode.ASK
    allowed_tools: list[str] = Field(default_factory=list)
    denied_tools: list[str] = Field(default_factory=list)
    max_risk: str = "confirm"
    allow_network: bool = True
    allow_shell: bool = False

    def can_use_tool(self, tool_name: str, risk: str = "safe") -> bool:
        """Return True if this agent is permitted to invoke ``tool_name`` at ``risk``."""
        if tool_name in self.denied_tools:
            return False
        if self.allowed_tools and tool_name not in self.allowed_tools:
            return False
        return _RISK_ORDER.get(risk.lower(), 2) <= _RISK_ORDER.get(self.max_risk.lower(), 1)


class AgentConfig(BaseModel):
    id: str = Field(default_factory=lambda: f"agent-{uuid.uuid4().hex[:10]}")
    name: str = Field(min_length=1, max_length=80)
    role: str = Field(min_length=1, max_length=120)
    responsibilities: list[str] = Field(default_factory=list)
    capabilities: list[str] = Field(default_factory=list)
    kind: AgentKind = AgentKind.PERMANENT
    tools: list[str] = Field(default_factory=list)
    model_config_spec: ModelConfig = Field(default_factory=ModelConfig)
    memory_access: MemoryAccess = Field(default_factory=MemoryAccess)
    permissions: PermissionBoundary = Field(default_factory=PermissionBoundary)
    status: AgentStatus = AgentStatus.CREATED
    active: bool = True
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AgentLifecycleEvent(BaseModel):
    id: str = Field(default_factory=lambda: f"evt-{uuid.uuid4().hex[:10]}")
    agent_id: str
    event_type: str
    from_status: AgentStatus | None = None
    to_status: AgentStatus | None = None
    detail: str = ""
    ts: float = Field(default_factory=time.time)
