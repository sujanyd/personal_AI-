"""Tests for the hybrid multi-agent memory architecture."""

from __future__ import annotations

import time

import pytest

from jarvis.memory.hybrid import (
    DuplicateMemoryError,
    HybridMemoryStore,
    MemoryLayer,
    MemoryPermissionError,
)


def test_agent_memory_isolation_and_no_silent_overwrite(tmp_path):
    store = HybridMemoryStore(tmp_path / "hybrid.db")
    entry = store.create(
        layer=MemoryLayer.AGENT,
        owner_id="builtin-researcher",
        content="Prefer primary sources over blog posts.",
        verified=True,
        source="experience",
        source_ref="wf-1",
    )
    assert store.get(entry.id, requester_id="builtin-researcher") is not None

    with pytest.raises(MemoryPermissionError):
        store.get(entry.id, requester_id="builtin-analyst")

    with pytest.raises(MemoryPermissionError):
        store.update(entry.id, requester_id="builtin-analyst", content="Overwritten!")

    assert store.search("primary sources", requester_id="builtin-analyst") == []
    store.close()


def test_shared_workflow_and_temporary_memory_with_ttl(tmp_path):
    store = HybridMemoryStore(tmp_path / "hybrid.db")
    shared = store.create(
        layer=MemoryLayer.SHARED,
        owner_id="builtin-researcher",
        content="API rate limit is 60 req/min.",
        verified=True,
        source="docs",
        source_ref="https://example.com/limits",
        read_acl=["builtin-researcher", "builtin-analyst"],
    )
    assert len(store.search("rate limit", requester_id="builtin-analyst")) == 1
    assert store.search("rate limit", requester_id="builtin-tester") == []

    wf_mem = store.create(
        layer=MemoryLayer.WORKFLOW,
        scope_id="wf-42",
        owner_id="builtin-planner",
        content="Target module is auth.py",
    )
    assert store.get(wf_mem.id, requester_id="builtin-developer") is not None

    temp = store.create(
        layer=MemoryLayer.TEMPORARY,
        owner_id="builtin-developer",
        content="ephemeral scratch",
        ttl_s=0.01,
    )
    time.sleep(0.02)
    assert store.get(temp.id, requester_id="builtin-developer") is None

    with pytest.raises(DuplicateMemoryError):
        store.create(
            layer=MemoryLayer.SHARED,
            owner_id="builtin-researcher",
            content="api rate limit is 60 req/min.",
        )

    updated = store.update(
        shared.id, requester_id="builtin-researcher", content="Limit is 120/min."
    )
    assert updated.version == 2
    assert store.delete(shared.id, requester_id="user") is True
    store.close()


def test_hybrid_memory_persistence_across_restarts(tmp_path):
    db_path = tmp_path / "persist_hybrid.db"
    s1 = HybridMemoryStore(db_path)
    entry = s1.create(
        layer=MemoryLayer.USER,
        owner_id="user",
        content="Always use pytest for Python verification.",
        verified=True,
        source="user_instruction",
    )
    s1.close()

    s2 = HybridMemoryStore(db_path)
    loaded = s2.get(entry.id, requester_id="user")
    assert loaded is not None
    assert loaded.verified is True
    assert loaded.source == "user_instruction"
    s2.close()
