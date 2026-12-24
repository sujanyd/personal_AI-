"""Models for direct, evidence-backed inter-agent communication."""

from __future__ import annotations

import time
import uuid
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field


class MessageKind(StrEnum):
    INFO_REQUEST = "info_request"
    RESEARCH_SHARE = "research_share"
    VALIDATION_REQUEST = "validation_request"
    BLOCKER = "blocker"
    TASK_STATUS = "task_status"
    CHALLENGE = "challenge"
    RESOLUTION = "resolution"
    COORDINATOR_INTERVENTION = "coordinator_intervention"


class EvidenceItem(BaseModel):
    source: str
    summary: str
    data: dict[str, Any] = Field(default_factory=dict)


class AgentMessage(BaseModel):
    id: str = Field(default_factory=lambda: f"msg-{uuid.uuid4().hex[:10]}")
    sender_id: str
    recipient_id: str
    kind: MessageKind
    content: str = Field(min_length=1)
    evidence: list[EvidenceItem] = Field(default_factory=list)
    workflow_id: str | None = None
    task_id: str | None = None
    reply_to: str | None = None
    token_count: int = 0
    ts: float = Field(default_factory=time.time)


class CommPolicy(BaseModel):
    max_messages_per_workflow: int = Field(default=20, ge=1)
    max_tokens_per_message: int = Field(default=2000, ge=50)
    max_ping_pong_turns: int = Field(default=4, ge=2)
    dedupe_window_s: float = Field(default=60.0, ge=0.0)
