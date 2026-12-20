"""Conversations are kept for good: they survive restarts, are searchable and backed up."""

from __future__ import annotations

import sqlite3
from pathlib import Path

from fastapi.testclient import TestClient

from jarvis.app import create_jarvis
from jarvis.config import Settings
from jarvis.memory.store import MemoryStore
from jarvis.server.app import create_app
from jarvis.tools.base import ToolContext
from jarvis.tools.memory_tools import SearchConversationsArgs, search_conversations


def test_history_survives_a_restart(tmp_path: Path) -> None:
    db = tmp_path / "jarvis.db"
    store = MemoryStore(db)
    store.add_message("me", "user", "My favourite film is Arrival")
    store.add_message("me", "assistant", "Noted, sir.")
    store.close()

    again = MemoryStore(db)
    assert [m["content"] for m in again.history("me")] == [
        "My favourite film is Arrival",
        "Noted, sir.",
    ]
    again.close()


def test_search_finds_old_messages(memory: MemoryStore) -> None:
    memory.add_message("me", "user", "Remind me which pizza place we liked: Luigi's on Elm St")
    for i in range(50):
        memory.add_message("me", "user", f"filler message {i}")
    hits = memory.search_messages("pizza place")
    assert hits and "Luigi" in hits[0]["content"]
    assert memory.search_messages("??") == []


def test_old_databases_get_their_messages_indexed(tmp_path: Path) -> None:
    db = tmp_path / "old.db"
    raw = sqlite3.connect(db)
    raw.execute(
        "CREATE TABLE messages (id INTEGER PRIMARY KEY, session_id TEXT NOT NULL, "
        "role TEXT NOT NULL, content TEXT NOT NULL, created_at REAL NOT NULL)"
    )
    raw.execute("INSERT INTO messages VALUES (1, 's-abc', 'user', 'my dog is called Bruno', 1.0)")
    raw.commit()
    raw.close()

    store = MemoryStore(db)
    assert store.search_messages("Bruno")[0]["content"] == "my dog is called Bruno"
    store.close()


def test_split_conversations_are_joined_in_order(memory: MemoryStore) -> None:
    memory.add_message("s-one", "user", "first")
    memory.add_message("cli", "user", "second")
    memory.add_message("me", "user", "third")
    assert memory.adopt_messages("me") == 2
    assert [m["content"] for m in memory.history("me")] == ["first", "second", "third"]


def test_backup_is_daily_and_pruned(memory: MemoryStore, tmp_path: Path) -> None:
    memory.add_message("me", "user", "keep me safe")
    folder = tmp_path / "backups"
    for day in ("2026-01-01", "2026-01-02", "2026-01-03"):
        (folder / f"jarvis-{day}.db").parent.mkdir(exist_ok=True)
        (folder / f"jarvis-{day}.db").write_bytes(b"")
    saved = memory.backup(folder, keep=2)
    assert saved is not None and saved.exists()
    assert memory.backup(folder, keep=2) is None  # once a day
    assert len(list(folder.glob("jarvis-*.db"))) == 2
    copy = sqlite3.connect(saved)
    assert copy.execute("SELECT content FROM messages").fetchone()[0] == "keep me safe"
    copy.close()


def test_startup_joins_history_and_backs_up(settings: Settings) -> None:
    store = MemoryStore(settings.db_path)
    store.add_message("s-xyz", "user", "hello from the browser")
    store.close()

    j = create_jarvis(settings)
    assert j.memory.history(settings.conversation_id)[0]["content"] == "hello from the browser"
    assert list((settings.data_dir / "backups").glob("jarvis-*.db"))
    j.memory.close()


async def test_search_conversations_tool(ctx: ToolContext) -> None:
    ctx.memory.add_message("me", "user", "I'm flying to Lisbon on the 3rd")
    res = await search_conversations(SearchConversationsArgs(query="Lisbon trip"), ctx)
    assert res.ok and "Lisbon" in res.content
    empty = await search_conversations(SearchConversationsArgs(query="zebra"), ctx)
    assert "No past conversation" in empty.content


def test_history_endpoint_returns_the_transcript(settings: Settings) -> None:
    j = create_jarvis(settings)
    j.memory.add_message("me", "user", "hi")
    j.memory.add_message("me", "assistant", "Hello, sir.")
    with TestClient(create_app(settings, j)) as client:
        body = client.get("/api/history/me").json()
    assert [m["content"] for m in body["messages"]] == ["hi", "Hello, sir."]
    assert all("created_at" in m for m in body["messages"])
