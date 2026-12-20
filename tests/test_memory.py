import time

import pytest

from jarvis.memory.embed import HashingEmbedder, cosine
from jarvis.memory.store import MemoryStore


def test_embedder_is_deterministic_and_normalised():
    e = HashingEmbedder()
    a, b = e.embed("My sister Ayesha lives in Dhaka"), e.embed("My sister Ayesha lives in Dhaka")
    assert a == b
    assert cosine(a, a) == pytest.approx(1.0, abs=1e-6)
    assert cosine(a, e.embed("sister Ayesha")) > cosine(a, e.embed("quarterly tax return"))


def test_remember_dedupes_near_duplicates(memory: MemoryStore):
    f1, created1 = memory.remember("User's favourite colour is blue")
    f2, created2 = memory.remember("User's favourite colour is blue.")
    assert created1 and not created2 and f1.id == f2.id
    assert memory.count_facts() == 1
    with pytest.raises(ValueError):
        memory.remember("   ")


def test_hybrid_recall_ranks_relevant_fact_first(memory: MemoryStore):
    memory.remember("User's sister is called Ayesha", "person")
    memory.remember("User is allergic to peanuts", "health")
    memory.remember("User drives a red Tesla Model 3")
    memory.remember("User's favourite band is Coldplay", "preference")
    assert memory.recall("what is my sister's name")[0].text.startswith("User's sister")
    assert "peanuts" in memory.recall("do I have any allergies?")[0].text
    assert "Coldplay" in memory.recall("which band do I like")[0].text
    assert "Tesla" in memory.recall("what car do i drive")[0].text


def test_forget(memory: MemoryStore):
    fact, _ = memory.remember("User works at Acme Corp")
    memory.remember("User likes tea")
    assert memory.forget_matching("where do I work")[0].id == fact.id
    assert memory.count_facts() == 1
    assert not memory.forget(9999)


def test_history_and_reminders(memory: MemoryStore):
    for i in range(5):
        memory.add_message("s1", "user", f"q{i}")
        memory.add_message("s1", "assistant", f"a{i}")
    hist = memory.history("s1", limit=4)
    assert [m["content"] for m in hist] == ["q3", "a3", "q4", "a4"]
    assert memory.clear_history("s1") == 10

    now = time.time()
    once = memory.add_reminder("stretch", now - 1)
    rep = memory.add_reminder("water", now - 1, every_s=3600)
    later = memory.add_reminder("later", now + 3600)
    assert {r["id"] for r in memory.due_reminders(now)} == {once, rep}
    for r in memory.due_reminders(now):
        memory.complete_reminder(r["id"], r["every_s"], r["due_at"])
    pending = {r["id"]: r for r in memory.pending_reminders()}
    assert once not in pending and pending[rep]["due_at"] > now and later in pending
    assert memory.cancel_reminder(later) and not memory.cancel_reminder(later)


def test_traces_and_stats(memory: MemoryStore):
    memory.start_run("r1", "s", "hi", "offline")
    memory.log_tool_call("r1", "get_time", {}, True, "auto", "now", 1.5)
    memory.finish_run("r1", status="ok", output="hello", steps=1, ms=12.0)
    detail = memory.run_detail("r1")
    assert detail["status"] == "ok" and detail["tool_calls"][0]["name"] == "get_time"
    stats = memory.stats()
    assert stats["runs"] == 1 and stats["latency_ms"]["p50"] == 12.0
    assert stats["tools"][0] == {"name": "get_time", "calls": 1, "avg_ms": 1.5, "success_rate": 1.0}
    assert memory.run_detail("missing") is None


def test_persists_to_disk(tmp_path):
    path = tmp_path / "j.db"
    s = MemoryStore(path)
    s.remember("User was born in 2004")
    s.close()
    assert MemoryStore(path).recall("when was I born")[0].text == "User was born in 2004"
