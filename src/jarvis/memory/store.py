"""SQLite-backed persistence: long-term facts, chat history, reminders and run traces.

Facts are retrieved with *hybrid search*: SQLite FTS5 (BM25 keyword ranking) and cosine
similarity over hashed embeddings are fused with Reciprocal Rank Fusion, so "what's my sister
called" finds "Ayesha is my sister" even without a shared keyword ranking first.
"""

from __future__ import annotations

import json
import re
import sqlite3
import threading
import time
from array import array
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from jarvis.memory.embed import Embedder, HashingEmbedder, tokenize
from jarvis.timeparse import WEEKDAYS_EVERY, next_weekday_after

SCHEMA = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=FULL;
PRAGMA foreign_keys=ON;
CREATE TABLE IF NOT EXISTS facts (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    category TEXT NOT NULL DEFAULT 'general',
    source TEXT NOT NULL DEFAULT 'user',
    vector BLOB NOT NULL,
    created_at REAL NOT NULL,
    last_used REAL,
    uses INTEGER NOT NULL DEFAULT 0
);
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(text, content='facts', content_rowid='id');
CREATE TRIGGER IF NOT EXISTS facts_ai AFTER INSERT ON facts BEGIN
  INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TRIGGER IF NOT EXISTS facts_ad AFTER DELETE ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
END;
CREATE TRIGGER IF NOT EXISTS facts_au AFTER UPDATE OF text ON facts BEGIN
  INSERT INTO facts_fts(facts_fts, rowid, text) VALUES ('delete', old.id, old.text);
  INSERT INTO facts_fts(rowid, text) VALUES (new.id, new.text);
END;
CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS messages_session ON messages(session_id, id);
CREATE VIRTUAL TABLE IF NOT EXISTS messages_fts USING fts5(
    content, content='messages', content_rowid='id'
);
CREATE TRIGGER IF NOT EXISTS messages_ai AFTER INSERT ON messages BEGIN
  INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_ad AFTER DELETE ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
END;
CREATE TRIGGER IF NOT EXISTS messages_au AFTER UPDATE OF content ON messages BEGIN
  INSERT INTO messages_fts(messages_fts, rowid, content) VALUES ('delete', old.id, old.content);
  INSERT INTO messages_fts(rowid, content) VALUES (new.id, new.content);
END;
CREATE TABLE IF NOT EXISTS reminders (
    id INTEGER PRIMARY KEY,
    text TEXT NOT NULL,
    due_at REAL NOT NULL,
    every_s REAL,
    status TEXT NOT NULL DEFAULT 'pending',
    session_id TEXT NOT NULL DEFAULT 'default',
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS reminders_due ON reminders(status, due_at);
CREATE TABLE IF NOT EXISTS runs (
    id TEXT PRIMARY KEY,
    session_id TEXT NOT NULL,
    input TEXT NOT NULL,
    output TEXT,
    mode TEXT NOT NULL,
    status TEXT NOT NULL,
    error TEXT,
    steps INTEGER NOT NULL DEFAULT 0,
    input_tokens INTEGER NOT NULL DEFAULT 0,
    output_tokens INTEGER NOT NULL DEFAULT 0,
    started_at REAL NOT NULL,
    ms REAL
);
CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY,
    run_id TEXT NOT NULL,
    name TEXT NOT NULL,
    args TEXT NOT NULL,
    ok INTEGER NOT NULL,
    decision TEXT NOT NULL,
    result TEXT NOT NULL,
    ms REAL NOT NULL,
    created_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS tool_calls_run ON tool_calls(run_id);
"""


@dataclass(slots=True)
class Fact:
    id: int
    text: str
    category: str
    created_at: float
    score: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "text": self.text,
            "category": self.category,
            "created_at": self.created_at,
            "score": round(self.score, 4),
        }


def _pack(vec: list[float]) -> bytes:
    return array("f", vec).tobytes()


class MemoryStore:
    DUPLICATE_THRESHOLD = 0.9

    def __init__(self, path: Path | str = ":memory:", embedder: Embedder | None = None) -> None:
        if isinstance(path, Path):
            path.parent.mkdir(parents=True, exist_ok=True)
        self._db = sqlite3.connect(str(path), check_same_thread=False)
        self._db.row_factory = sqlite3.Row
        self._lock = threading.RLock()
        self.embedder = embedder or HashingEmbedder()
        with self._lock:
            self._db.executescript(SCHEMA)
            # runs still "running" belong to a process that died (crash, kill -9, power cut)
            self._db.execute(
                "UPDATE runs SET status='interrupted', error='process stopped "
                "before the run finished' WHERE status='running'"
            )
            # databases made before the conversation index existed: index their old messages
            if self._db.execute("PRAGMA user_version").fetchone()[0] < 1:
                self._db.execute("INSERT INTO messages_fts(messages_fts) VALUES ('rebuild')")
                self._db.execute("PRAGMA user_version = 1")
            self._db.commit()
            rows = self._db.execute("SELECT id, vector FROM facts ORDER BY id").fetchall()
        # In-memory vector index (rows x dim). Matrix products keep dedupe and recall fast at
        # thousands of facts; SQLite stays the source of truth.
        dim = self.embedder.dim
        self._ids = np.array([r["id"] for r in rows], dtype=np.int64)
        self._mat = (
            np.frombuffer(b"".join(r["vector"] for r in rows), dtype=np.float32)
            .reshape(len(rows), dim)
            .copy()
            if rows
            else np.zeros((0, dim), np.float32)
        )

    def close(self) -> None:
        with self._lock:
            self._db.close()

    def _exec(self, sql: str, params: tuple[Any, ...] = ()) -> sqlite3.Cursor:
        with self._lock:
            cur = self._db.execute(sql, params)
            self._db.commit()
            return cur

    def _all(self, sql: str, params: tuple[Any, ...] = ()) -> list[sqlite3.Row]:
        with self._lock:
            return self._db.execute(sql, params).fetchall()

    # ---------------------------------------------------------------- facts
    def remember(
        self, text: str, category: str = "general", source: str = "user"
    ) -> tuple[Fact, bool]:
        """Store a fact; near-duplicates update the old row. Returns (fact, created)."""
        text = " ".join(text.split()).strip()
        if not text:
            raise ValueError("fact text is empty")
        vec = self.embedder.embed(text)
        qv = np.asarray(vec, dtype=np.float32)
        with self._lock:
            if len(self._ids):
                sims = self._mat @ qv
                best = int(np.argmax(sims))
                if sims[best] >= self.DUPLICATE_THRESHOLD:
                    fid = int(self._ids[best])
                    self._exec(
                        "UPDATE facts SET text=?, category=?, vector=? WHERE id=?",
                        (text, category, _pack(vec), fid),
                    )
                    self._mat[best] = qv
                    return Fact(fid, text, category, time.time()), False
            now = time.time()
            cur = self._exec(
                "INSERT INTO facts(text, category, source, vector, created_at) VALUES (?,?,?,?,?)",
                (text, category, source, _pack(vec), now),
            )
            fid = int(cur.lastrowid or 0)
            self._ids = np.append(self._ids, fid)
            self._mat = np.vstack([self._mat, qv[None, :]])
            return Fact(fid, text, category, now), True

    def forget(self, fact_id: int) -> bool:
        with self._lock:
            removed = self._exec("DELETE FROM facts WHERE id=?", (fact_id,)).rowcount > 0
            keep = self._ids != fact_id
            self._ids, self._mat = self._ids[keep], self._mat[keep]
            return removed

    def forget_matching(self, query: str) -> list[Fact]:
        hits = [f for f in self.recall(query, k=3) if f.score >= 0.4]
        for f in hits[:1]:
            self.forget(f.id)
        return hits[:1]

    def list_facts(self, limit: int = 100) -> list[Fact]:
        rows = self._all(
            "SELECT id, text, category, created_at FROM facts ORDER BY id DESC LIMIT ?", (limit,)
        )
        return [Fact(r["id"], r["text"], r["category"], r["created_at"]) for r in rows]

    def count_facts(self) -> int:
        return int(self._all("SELECT COUNT(*) AS n FROM facts")[0]["n"])

    def _keyword_ranks(self, query: str, limit: int) -> list[int]:
        terms = [re.sub(r"[^a-z0-9]", "", t) for t in tokenize(query)]
        terms = [t for t in terms if t]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"*' for t in terms)
        try:
            rows = self._all(
                "SELECT rowid FROM facts_fts WHERE facts_fts MATCH ? "
                "ORDER BY bm25(facts_fts) LIMIT ?",
                (match, limit),
            )
        except sqlite3.OperationalError:
            return []
        return [r["rowid"] for r in rows]

    def recall(self, query: str, k: int = 5, rrf_k: int = 60) -> list[Fact]:
        with self._lock:
            if not len(self._ids):
                return []
            sims = self._mat @ np.asarray(self.embedder.embed(query), dtype=np.float32)
            order = np.argsort(-sims)[:50]
            semantic = [int(self._ids[i]) for i in order if sims[i] > 0.05]
        keyword = self._keyword_ranks(query, 50)
        fused: dict[int, float] = {}
        for ranking in (semantic, keyword):
            for rank, fid in enumerate(ranking):
                fused[fid] = fused.get(fid, 0.0) + 1.0 / (rrf_k + rank + 1)
        best = sorted(fused, key=lambda i: -fused[i])[:k]
        if not best:
            return []
        marks = ",".join("?" * len(best))
        by_id = {
            r["id"]: r
            for r in self._all(
                f"SELECT id, text, category, created_at FROM facts WHERE id IN ({marks})",  # noqa: S608
                tuple(best),
            )
        }
        best = [fid for fid in best if fid in by_id]
        now = time.time()
        for fid in best:
            self._exec("UPDATE facts SET uses=uses+1, last_used=? WHERE id=?", (now, fid))
        return [
            Fact(
                fid,
                by_id[fid]["text"],
                by_id[fid]["category"],
                by_id[fid]["created_at"],
                fused[fid] * 30,
            )  # scale RRF (max ~0.033) to a friendlier 0..1-ish range
            for fid in best
        ]

    # ---------------------------------------------------------------- chat history
    def add_message(self, session_id: str, role: str, content: str) -> None:
        self._exec(
            "INSERT INTO messages(session_id, role, content, created_at) VALUES (?,?,?,?)",
            (session_id, role, content, time.time()),
        )

    def history(self, session_id: str, limit: int = 20) -> list[dict[str, str]]:
        return [
            {"role": m["role"], "content": m["content"]} for m in self.transcript(session_id, limit)
        ]

    def transcript(self, session_id: str, limit: int = 50) -> list[dict[str, Any]]:
        """The last ``limit`` messages of a conversation, oldest first, with timestamps."""
        rows = self._all(
            "SELECT role, content, created_at FROM messages WHERE session_id=? "
            "ORDER BY id DESC LIMIT ?",
            (session_id, limit),
        )
        return [dict(r) for r in reversed(rows)]

    def search_messages(
        self, query: str, session_id: str | None = None, limit: int = 8
    ) -> list[dict[str, Any]]:
        """Keyword search over every past conversation, best matches first."""
        terms = [t for t in tokenize(query) if len(t) > 1]
        if not terms:
            return []
        match = " OR ".join(f'"{t}"' for t in terms)
        sql = (
            "SELECT m.id, m.session_id, m.role, m.content, m.created_at FROM messages_fts f "
            "JOIN messages m ON m.id = f.rowid WHERE messages_fts MATCH ?"
        )
        params: tuple[Any, ...] = (match,)
        if session_id is not None:
            sql += " AND m.session_id = ?"
            params += (session_id,)
        sql += " ORDER BY bm25(messages_fts) LIMIT ?"
        return [dict(r) for r in self._all(sql, (*params, limit))]

    def adopt_messages(self, session_id: str) -> int:
        """Move messages saved under any other conversation id into ``session_id``.

        Older versions gave each browser its own random id, which split one person's
        history into pieces; this joins them back up, keeping their original order.
        """
        return self._exec(
            "UPDATE messages SET session_id=? WHERE session_id != ?", (session_id, session_id)
        ).rowcount

    def message_count(self) -> int:
        return int(self._all("SELECT COUNT(*) AS n FROM messages")[0]["n"])

    def backup(self, folder: Path, keep: int = 7) -> Path | None:
        """Copy the database to ``folder/jarvis-YYYY-MM-DD.db`` once a day; keep the newest few.

        Uses SQLite's online backup, so it is a consistent copy even while Jarvis is running.
        """
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"jarvis-{time.strftime('%Y-%m-%d')}.db"
        if target.exists():
            return None
        partial = target.with_suffix(".partial")
        dest = sqlite3.connect(str(partial))
        try:
            with self._lock:
                self._db.backup(dest)
        finally:
            dest.close()
        partial.replace(target)
        for old in sorted(folder.glob("jarvis-*.db"))[:-keep]:
            old.unlink(missing_ok=True)
        return target

    def clear_history(self, session_id: str) -> int:
        return self._exec("DELETE FROM messages WHERE session_id=?", (session_id,)).rowcount

    # ---------------------------------------------------------------- reminders
    MAX_PENDING_REMINDERS = 500

    def add_reminder(
        self, text: str, due_at: float, every_s: float | None = None, session_id: str = "default"
    ) -> int:
        if len(self.pending_reminders()) >= self.MAX_PENDING_REMINDERS:
            raise ValueError(f"too many pending reminders ({self.MAX_PENDING_REMINDERS} max)")
        cur = self._exec(
            "INSERT INTO reminders(text, due_at, every_s, session_id, created_at) "
            "VALUES (?,?,?,?,?)",
            (text, due_at, every_s, session_id, time.time()),
        )
        return int(cur.lastrowid or 0)

    def due_reminders(self, now: float) -> list[dict[str, Any]]:
        rows = self._all(
            "SELECT * FROM reminders WHERE status='pending' AND due_at<=? ORDER BY due_at", (now,)
        )
        return [dict(r) for r in rows]

    def complete_reminder(self, reminder_id: int, every_s: float | None, due_at: float) -> None:
        if every_s == WEEKDAYS_EVERY:
            nxt = next_weekday_after(due_at, max(due_at, time.time()))
            self._exec("UPDATE reminders SET due_at=? WHERE id=?", (nxt, reminder_id))
        elif every_s and every_s > 0:
            nxt = due_at + every_s
            while nxt <= time.time():
                nxt += every_s
            self._exec("UPDATE reminders SET due_at=? WHERE id=?", (nxt, reminder_id))
        else:
            self._exec("UPDATE reminders SET status='done' WHERE id=?", (reminder_id,))

    def cancel_reminder(self, reminder_id: int) -> bool:
        return (
            self._exec(
                "UPDATE reminders SET status='cancelled' WHERE id=? AND status='pending'",
                (reminder_id,),
            ).rowcount
            > 0
        )

    def pending_reminders(self) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._all("SELECT * FROM reminders WHERE status='pending' ORDER BY due_at")
        ]

    def next_due(self) -> float | None:
        rows = self._all("SELECT MIN(due_at) AS d FROM reminders WHERE status='pending'")
        return rows[0]["d"] if rows and rows[0]["d"] is not None else None

    # ---------------------------------------------------------------- traces
    def start_run(self, run_id: str, session_id: str, text: str, mode: str) -> None:
        self._exec(
            "INSERT INTO runs(id, session_id, input, mode, status, started_at) "
            "VALUES (?,?,?,?,?,?)",
            (run_id, session_id, text, mode, "running", time.time()),
        )

    def finish_run(
        self,
        run_id: str,
        *,
        status: str,
        output: str | None = None,
        error: str | None = None,
        steps: int = 0,
        input_tokens: int = 0,
        output_tokens: int = 0,
        ms: float = 0.0,
    ) -> None:
        self._exec(
            "UPDATE runs SET status=?, output=?, error=?, steps=?, input_tokens=?, "
            "output_tokens=?, ms=? WHERE id=?",
            (status, output, error, steps, input_tokens, output_tokens, ms, run_id),
        )

    def log_tool_call(
        self,
        run_id: str,
        name: str,
        args: dict[str, Any],
        ok: bool,
        decision: str,
        result: str,
        ms: float,
    ) -> None:
        self._exec(
            "INSERT INTO tool_calls(run_id, name, args, ok, decision, result, ms, "
            "created_at) VALUES (?,?,?,?,?,?,?,?)",
            (
                run_id,
                name,
                json.dumps(args, default=str)[:4000],
                int(ok),
                decision,
                result[:4000],
                ms,
                time.time(),
            ),
        )

    def runs(self, limit: int = 50) -> list[dict[str, Any]]:
        return [
            dict(r)
            for r in self._all("SELECT * FROM runs ORDER BY started_at DESC LIMIT ?", (limit,))
        ]

    def run_detail(self, run_id: str) -> dict[str, Any] | None:
        rows = self._all("SELECT * FROM runs WHERE id=?", (run_id,))
        if not rows:
            return None
        calls = self._all("SELECT * FROM tool_calls WHERE run_id=? ORDER BY id", (run_id,))
        return {**dict(rows[0]), "tool_calls": [dict(c) for c in calls]}

    def stats(self) -> dict[str, Any]:
        run_rows = self._all("SELECT status, ms FROM runs WHERE ms IS NOT NULL")
        latencies = sorted(r["ms"] for r in run_rows)

        def pct(p: float) -> float | None:
            if not latencies:
                return None
            return round(latencies[min(len(latencies) - 1, int(p * len(latencies)))], 1)

        tool_rows = self._all(
            "SELECT name, COUNT(*) AS n, AVG(ms) AS avg_ms, SUM(ok) AS ok "
            "FROM tool_calls GROUP BY name ORDER BY n DESC"
        )
        return {
            "runs": len(run_rows),
            "failed_runs": sum(1 for r in run_rows if r["status"] == "failed"),
            "latency_ms": {
                "p50": pct(0.5),
                "p95": pct(0.95),
                "max": latencies[-1] if latencies else None,
            },
            "facts": self.count_facts(),
            "tools": [
                {
                    "name": r["name"],
                    "calls": r["n"],
                    "avg_ms": round(r["avg_ms"], 1),
                    "success_rate": round(r["ok"] / r["n"], 3),
                }
                for r in tool_rows
            ],
        }
