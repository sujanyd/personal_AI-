"""Composition root: wires settings, storage, tools, brain and scheduler together."""

from __future__ import annotations

import logging
import sqlite3
from dataclasses import dataclass

from jarvis.agents import AgentRegistry, AgentStore, seed_builtin_agents
from jarvis.approvals import ApprovalGate
from jarvis.brain.agent import Agent
from jarvis.brain.llm import LLM, make_llm
from jarvis.config import Settings, get_settings
from jarvis.events import EventBus
from jarvis.memory.store import MemoryStore
from jarvis.scheduler import Scheduler
from jarvis.tools.base import ToolRegistry, build_registry

log = logging.getLogger(__name__)


@dataclass(slots=True)
class Jarvis:
    settings: Settings
    memory: MemoryStore
    bus: EventBus
    gate: ApprovalGate
    registry: ToolRegistry
    scheduler: Scheduler
    agent: Agent
    agents: AgentRegistry

    async def start(self) -> None:
        self.scheduler.start()

    async def stop(self) -> None:
        await self.scheduler.stop()
        self.agents.store.close()
        self.memory.close()


def create_jarvis(
    settings: Settings | None = None, *, llm: LLM | None = None, memory: MemoryStore | None = None
) -> Jarvis:
    settings = settings or get_settings()
    settings.ensure_dirs()
    bus = EventBus()
    memory = memory or MemoryStore(settings.db_path)
    moved = memory.adopt_messages(settings.conversation_id)
    if moved:
        log.info(
            "joined %d older messages into the %r conversation", moved, settings.conversation_id
        )
    if memory.message_count():
        try:
            if saved := memory.backup(settings.data_dir / "backups", settings.backups_to_keep):
                log.info("backed up memory to %s", saved)
        except (OSError, sqlite3.Error) as exc:  # a failed backup must never stop Jarvis
            log.warning("could not back up memory: %s", exc)
    gate = ApprovalGate(bus, settings.approval_mode, settings.approval_timeout_s)
    registry = build_registry(settings.plugins_dir)
    scheduler = Scheduler(memory, bus)
    if llm is None and settings.online:
        llm = make_llm(settings)
    agent = Agent(settings, registry, memory, bus, gate, llm, scheduler)
    scheduler.routine_runner = agent.run_routine
    agent_store = AgentStore(settings.db_path)
    agent_registry = AgentRegistry(agent_store, bus)
    seed_builtin_agents(agent_registry)
    log.info(
        "JARVIS ready: %d tools, %d agents, %s mode, approval=%s",
        len(registry),
        len(agent_registry.list()),
        agent.mode,
        settings.approval_mode.value,
    )
    return Jarvis(settings, memory, bus, gate, registry, scheduler, agent, agent_registry)
