"""Central Agent Registry for permanent and dynamically created agents."""

from __future__ import annotations

import builtins
import time
import uuid
from typing import Any

from jarvis.agents.models import (
    AgentConfig,
    AgentKind,
    AgentLifecycleEvent,
    AgentStatus,
    MemoryAccess,
    ModelConfig,
    PermissionBoundary,
)
from jarvis.agents.store import AgentStore
from jarvis.events import EventBus


class DuplicateAgentError(ValueError):
    """Raised when registering an agent whose ID or name already exists."""


class AgentNotFoundError(KeyError):
    """Raised when an operation targets a non-existent agent."""


class AgentRegistry:
    def __init__(self, store: AgentStore, bus: EventBus | None = None) -> None:
        self.store = store
        self.bus = bus

    def _emit_lifecycle(
        self,
        agent_id: str,
        event_type: str,
        from_status: AgentStatus | None = None,
        to_status: AgentStatus | None = None,
        detail: str = "",
    ) -> AgentLifecycleEvent:
        evt = AgentLifecycleEvent(
            agent_id=agent_id,
            event_type=event_type,
            from_status=from_status,
            to_status=to_status,
            detail=detail,
        )
        self.store.record_event(evt)
        if self.bus is not None:
            self.bus.emit(
                "agent.lifecycle",
                agent_id=agent_id,
                event_type=event_type,
                from_status=from_status.value if from_status else None,
                to_status=to_status.value if to_status else None,
                detail=detail,
            )
        return evt

    def register(self, config: AgentConfig) -> AgentConfig:
        if self.store.get_agent(config.id) is not None:
            raise DuplicateAgentError(f"Agent ID {config.id!r} is already registered")
        if self.store.get_agent_by_name(config.name) is not None:
            raise DuplicateAgentError(f"Agent name {config.name!r} is already registered")
        now = time.time()
        agent = config.model_copy(update={"created_at": now, "updated_at": now})
        self.store.save_agent(agent)
        self._emit_lifecycle(
            agent.id,
            "registered",
            to_status=agent.status,
            detail=f"Registered {agent.kind.value} agent {agent.name!r}",
        )
        return agent

    def create_dynamic(
        self,
        *,
        name: str,
        role: str,
        responsibilities: list[str] | None = None,
        capabilities: list[str] | None = None,
        tools: list[str] | None = None,
        model_config_spec: ModelConfig | None = None,
        memory_access: MemoryAccess | None = None,
        permissions: PermissionBoundary | None = None,
        temporary: bool = False,
        metadata: dict[str, Any] | None = None,
    ) -> AgentConfig:
        kind = AgentKind.TEMPORARY if temporary else AgentKind.DYNAMIC
        config = AgentConfig(
            id=f"dyn-{uuid.uuid4().hex[:10]}",
            name=name,
            role=role,
            responsibilities=responsibilities or [],
            capabilities=capabilities or [],
            kind=kind,
            tools=tools or [],
            model_config_spec=model_config_spec or ModelConfig(),
            memory_access=memory_access or MemoryAccess(private_namespace=f"agent:{name}"),
            permissions=permissions or PermissionBoundary(),
            status=AgentStatus.CREATED,
            active=True,
            metadata=metadata or {},
        )
        return self.register(config)

    def get(self, agent_id: str) -> AgentConfig | None:
        return self.store.get_agent(agent_id)

    def get_by_name(self, name: str) -> AgentConfig | None:
        return self.store.get_agent_by_name(name)

    def list(self, *, active_only: bool = False) -> builtins.list[AgentConfig]:
        return self.store.list_agents(active_only=active_only)

    def find_by_capability(
        self, capability: str, *, active_only: bool = True
    ) -> builtins.list[AgentConfig]:
        cap = capability.strip().lower()
        return [
            a
            for a in self.store.list_agents(active_only=active_only)
            if any(c.lower() == cap for c in a.capabilities)
        ]

    def update(self, agent_id: str, **changes: Any) -> AgentConfig:
        existing = self.store.get_agent(agent_id)
        if existing is None:
            raise AgentNotFoundError(agent_id)
        if "id" in changes and changes["id"] != agent_id:
            raise ValueError("Cannot change an agent's ID")
        if (
            "name" in changes
            and changes["name"].lower() != existing.name.lower()
            and self.store.get_agent_by_name(changes["name"]) is not None
        ):
            raise DuplicateAgentError(f"Agent name {changes['name']!r} is already registered")
        changes["updated_at"] = time.time()
        updated = existing.model_copy(update=changes)
        self.store.save_agent(updated)
        self._emit_lifecycle(
            agent_id,
            "updated",
            from_status=existing.status,
            to_status=updated.status,
            detail=f"Updated fields: {', '.join(sorted(k for k in changes if k != 'updated_at'))}",
        )
        return updated

    def activate(self, agent_id: str) -> AgentConfig:
        existing = self.store.get_agent(agent_id)
        if existing is None:
            raise AgentNotFoundError(agent_id)
        next_status = AgentStatus.IDLE if existing.status == AgentStatus.PAUSED else existing.status
        updated = existing.model_copy(
            update={"active": True, "status": next_status, "updated_at": time.time()}
        )
        self.store.save_agent(updated)
        self._emit_lifecycle(
            agent_id, "activated", from_status=existing.status, to_status=updated.status
        )
        return updated

    def deactivate(self, agent_id: str) -> AgentConfig:
        existing = self.store.get_agent(agent_id)
        if existing is None:
            raise AgentNotFoundError(agent_id)
        updated = existing.model_copy(
            update={"active": False, "status": AgentStatus.PAUSED, "updated_at": time.time()}
        )
        self.store.save_agent(updated)
        self._emit_lifecycle(
            agent_id, "deactivated", from_status=existing.status, to_status=updated.status
        )
        return updated

    def transition_status(
        self, agent_id: str, to_status: AgentStatus, detail: str = ""
    ) -> AgentConfig:
        existing = self.store.get_agent(agent_id)
        if existing is None:
            raise AgentNotFoundError(agent_id)
        updated = existing.model_copy(update={"status": to_status, "updated_at": time.time()})
        self.store.save_agent(updated)
        self._emit_lifecycle(
            agent_id,
            "status_changed",
            from_status=existing.status,
            to_status=to_status,
            detail=detail,
        )
        return updated

    def terminate(self, agent_id: str, reason: str = "") -> AgentConfig:
        existing = self.store.get_agent(agent_id)
        if existing is None:
            raise AgentNotFoundError(agent_id)
        updated = existing.model_copy(
            update={"active": False, "status": AgentStatus.TERMINATED, "updated_at": time.time()}
        )
        self.store.save_agent(updated)
        self._emit_lifecycle(
            agent_id,
            "terminated",
            from_status=existing.status,
            to_status=AgentStatus.TERMINATED,
            detail=reason,
        )
        return updated

    def enforce_permission(self, agent_id: str, tool_name: str, risk: str = "safe") -> bool:
        agent = self.store.get_agent(agent_id)
        if agent is None:
            raise AgentNotFoundError(agent_id)
        if not agent.active or agent.status == AgentStatus.TERMINATED:
            return False
        if agent.tools and tool_name not in agent.tools:
            return False
        return agent.permissions.can_use_tool(tool_name, risk)

    def events(self, agent_id: str, limit: int = 100) -> builtins.list[AgentLifecycleEvent]:
        return self.store.list_events(agent_id, limit=limit)
