"""Multi-agent infrastructure: registry, models, persistence, and built-in agents."""

from jarvis.agents.base import AgentInterface, AgentResult, BaseAgent
from jarvis.agents.builtins import BUILTIN_AGENTS, seed_builtin_agents
from jarvis.agents.models import (
    AgentConfig,
    AgentKind,
    AgentLifecycleEvent,
    AgentStatus,
    MemoryAccess,
    ModelConfig,
    PermissionBoundary,
)
from jarvis.agents.registry import AgentNotFoundError, AgentRegistry, DuplicateAgentError
from jarvis.agents.store import AgentStore

__all__ = [
    "AgentConfig",
    "AgentInterface",
    "AgentKind",
    "AgentLifecycleEvent",
    "AgentNotFoundError",
    "AgentRegistry",
    "AgentResult",
    "AgentStatus",
    "AgentStore",
    "BUILTIN_AGENTS",
    "BaseAgent",
    "DuplicateAgentError",
    "MemoryAccess",
    "ModelConfig",
    "PermissionBoundary",
    "seed_builtin_agents",
]
