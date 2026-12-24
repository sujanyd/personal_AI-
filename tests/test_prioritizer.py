"""Tests for intelligent task prioritization and agent allocation."""

from __future__ import annotations

import time

from jarvis.agents import AgentRegistry, AgentStore, seed_builtin_agents
from jarvis.execution.models import PersistentTask
from jarvis.execution.prioritizer import IntelligentPrioritizer, PriorityMetadata


def test_prioritizer_deadlines_dependencies_overrides_and_aging():
    now = time.time()
    p = IntelligentPrioritizer(aging_rate_per_min=1.0)

    t_blocked = PersistentTask(
        id="blocked",
        workflow_id="wf",
        title="Blocked",
        agent_id="a1",
        dependencies=["missing-dep"],
        priority=20,
    )
    t_urgent = PersistentTask(
        id="urgent",
        workflow_id="wf",
        title="Urgent",
        agent_id="a1",
        priority=5,
        created_at=now,
    )
    p.set_metadata("urgent", PriorityMetadata(user_priority=5, deadline_ts=now + 60))

    t_old_low = PersistentTask(
        id="old_low",
        workflow_id="wf",
        title="Old Low",
        agent_id="a1",
        priority=1,
        created_at=now - 6000,  # 100 minutes old -> +100 aging
    )

    t_override = PersistentTask(
        id="override",
        workflow_id="wf",
        title="User Override",
        agent_id="a1",
        priority=15,
        created_at=now,
    )
    p.set_user_priority("override", 15, override=True)

    ranked = p.rank([t_blocked, t_urgent, t_old_low, t_override], now=now)
    ids = [t.id for t, _ in ranked]
    assert ids[0] == "override"
    assert ids[1] == "urgent" or ids[1] == "old_low"
    assert ids[-1] == "blocked"
    assert ranked[-1][1].blocked is True
    assert "overdue" not in ranked[0][1].explanation
    assert "user override" in ranked[0][1].explanation


def test_agent_allocation_avoids_overloaded_agents(tmp_path):
    store = AgentStore(tmp_path / "alloc.db")
    reg = AgentRegistry(store)
    seed_builtin_agents(reg)

    p = IntelligentPrioritizer()
    dev = reg.get_by_name("Developer")
    assert dev is not None
    picked = p.allocate_agent("coding", reg, workloads={dev.id: 3})
    assert picked is not None
    assert picked.id == dev.id
    store.close()
