"""Tests for the multi-agent registry, persistence, permissions, and built-in agents."""

from __future__ import annotations

import pytest

from jarvis.agents import (
    AgentConfig,
    AgentKind,
    AgentNotFoundError,
    AgentRegistry,
    AgentStatus,
    AgentStore,
    DuplicateAgentError,
    PermissionBoundary,
    seed_builtin_agents,
)
from jarvis.events import EventBus


def _make_registry(tmp_path) -> AgentRegistry:
    store = AgentStore(tmp_path / "agents.db")
    bus = EventBus()
    return AgentRegistry(store, bus)


def test_register_retrieve_and_prevent_duplicates(tmp_path):
    reg = _make_registry(tmp_path)
    cfg = AgentConfig(
        id="custom-1",
        name="SecurityAuditor",
        role="Security Auditor",
        capabilities=["security_audit"],
        tools=["read_file"],
    )
    saved = reg.register(cfg)
    assert saved.id == "custom-1"
    assert reg.get("custom-1") is not None
    assert reg.get_by_name("securityauditor") is not None

    with pytest.raises(DuplicateAgentError):
        reg.register(cfg)
    with pytest.raises(DuplicateAgentError):
        reg.register(AgentConfig(id="custom-2", name="SecurityAuditor", role="Dup"))


def test_dynamic_and_temporary_agent_creation(tmp_path):
    reg = _make_registry(tmp_path)
    dyn = reg.create_dynamic(
        name="TempScraper",
        role="One-off Web Extractor",
        capabilities=["extraction"],
        tools=["fetch_page"],
        temporary=True,
    )
    assert dyn.id.startswith("dyn-")
    assert dyn.kind == AgentKind.TEMPORARY
    assert dyn.status == AgentStatus.CREATED
    assert dyn.active is True
    assert reg.find_by_capability("extraction")[0].id == dyn.id


def test_activation_deactivation_status_and_lifecycle_events(tmp_path):
    reg = _make_registry(tmp_path)
    agent = reg.create_dynamic(name="Worker", role="Task Runner")

    deactivated = reg.deactivate(agent.id)
    assert deactivated.active is False
    assert deactivated.status == AgentStatus.PAUSED

    activated = reg.activate(agent.id)
    assert activated.active is True
    assert activated.status == AgentStatus.IDLE

    running = reg.transition_status(agent.id, AgentStatus.RUNNING, detail="started job")
    assert running.status == AgentStatus.RUNNING

    terminated = reg.terminate(agent.id, reason="done")
    assert terminated.active is False
    assert terminated.status == AgentStatus.TERMINATED

    events = reg.events(agent.id)
    types = [e.event_type for e in events]
    assert types == ["registered", "deactivated", "activated", "status_changed", "terminated"]


def test_persistence_across_restarts(tmp_path):
    db_path = tmp_path / "persist.db"
    store1 = AgentStore(db_path)
    reg1 = AgentRegistry(store1)
    agent = reg1.create_dynamic(name="PersistentAgent", role="Memory Keeper", tools=["recall"])
    reg1.update(agent.id, role="Updated Role")
    store1.close()

    store2 = AgentStore(db_path)
    reg2 = AgentRegistry(store2)
    loaded = reg2.get(agent.id)
    assert loaded is not None
    assert loaded.name == "PersistentAgent"
    assert loaded.role == "Updated Role"
    assert len(reg2.events(agent.id)) == 2
    store2.close()


def test_permission_enforcement(tmp_path):
    reg = _make_registry(tmp_path)
    agent = reg.register(
        AgentConfig(
            name="Restricted",
            role="Read-only",
            tools=["read_file", "run_shell"],
            permissions=PermissionBoundary(
                allowed_tools=["read_file", "run_shell"],
                denied_tools=["run_shell"],
                max_risk="safe",
            ),
        )
    )
    assert reg.enforce_permission(agent.id, "read_file", "safe") is True
    assert reg.enforce_permission(agent.id, "read_file", "danger") is False
    assert reg.enforce_permission(agent.id, "run_shell", "safe") is False
    assert reg.enforce_permission(agent.id, "write_file", "safe") is False

    reg.deactivate(agent.id)
    assert reg.enforce_permission(agent.id, "read_file", "safe") is False

    with pytest.raises(AgentNotFoundError):
        reg.enforce_permission("missing", "read_file", "safe")


def test_seed_builtin_agents_idempotent(tmp_path):
    reg = _make_registry(tmp_path)
    added = seed_builtin_agents(reg)
    assert added == 8
    assert seed_builtin_agents(reg) == 0

    names = {a.name for a in reg.list()}
    assert names == {
        "Researcher",
        "Developer",
        "Code Reviewer",
        "Analyst",
        "Planner",
        "Browser Operator",
        "File Manager",
        "Tester",
    }
