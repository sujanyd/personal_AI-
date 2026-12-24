"""Extensible interface for specialized and dynamically created agents."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable

from jarvis.agents.models import AgentConfig, AgentStatus


@dataclass(slots=True)
class AgentResult:
    ok: bool
    output: str
    data: dict[str, Any] = field(default_factory=dict)
    error: str | None = None


@runtime_checkable
class AgentInterface(Protocol):
    """Protocol that any specialized J.A.R.V.I.S. agent must satisfy."""

    @property
    def config(self) -> AgentConfig: ...

    @property
    def status(self) -> AgentStatus: ...

    def can_handle(self, capability: str) -> bool: ...

    async def execute(self, task: str, context: dict[str, Any] | None = None) -> AgentResult: ...


class BaseAgent(ABC):
    """Convenience base class implementing common capability & permission checks."""

    def __init__(self, config: AgentConfig) -> None:
        self._config = config

    @property
    def config(self) -> AgentConfig:
        return self._config

    @property
    def status(self) -> AgentStatus:
        return self._config.status

    def can_handle(self, capability: str) -> bool:
        cap = capability.strip().lower()
        return any(c.lower() == cap for c in self._config.capabilities)

    @abstractmethod
    async def execute(self, task: str, context: dict[str, Any] | None = None) -> AgentResult:
        """Execute a delegated task within this agent's permission boundary."""
