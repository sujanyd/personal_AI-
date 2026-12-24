"""Hybrid multi-agent memory architecture with 5 scoped layers, ACLs, provenance, and TTL."""

from __future__ import annotations

import json
import sqlite3
import time
import uuid
from enum import StrEnum
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from jarvis.memory.embed import tokenize


class MemoryLayer(StrEnum):
    USER = "user"
    AGENT = "agent"
    SHARED = "shared"
    WORKFLOW = "workflow"
    TEMPORARY = "temporary"


class MemoryPermissionError(PermissionError):
    """Raised when an agent attempts an unauthorized memory read, write, or delete."""


class DuplicateMemoryError(ValueError):
    """Raised when an identical memory already exists in the same layer and scope."""


class MemoryEntry(BaseModel):
    id: str = Field(default_factory=lambda: f"mem-{uuid.uuid4().hex[:10]}")
    layer: MemoryLayer
    scope_id: str = "global"
    owner_id: str
    content: str = Field(min_length=1)
    verified: bool = False
    source: str = "agent"
    source_ref: str = ""
    read_acl: list[str] = Field(default_factory=list)
    write_acl: list[str] = Field(default_factory=list)
    version: int = 1
    expires_at: float | None = None
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS hybrid_memories (
    id TEXT PRIMARY KEY,
    layer TEXT NOT NULL,
    scope_id TEXT NOT NULL,
    owner_id TEXT NOT NULL,
    content TEXT NOT NULL,
    verified INTEGER NOT NULL,
    source TEXT NOT NULL,
    source_ref TEXT NOT NULL,
    read_acl_json TEXT NOT NULL,
    write_acl_json TEXT NOT NULL,
    version INTEGER NOT NULL,
    expires_at REAL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    metadata_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_hybrid_layer_scope ON hybrid_memories(layer, scope_id);
"""


class HybridMemoryStore:
    def __init__(self, path: str | Path) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def _can_read(self, entry: MemoryEntry, requester_id: str) -> bool:
        if requester_id == "user" or requester_id == entry.owner_id:
            return True
        if entry.layer == MemoryLayer.AGENT:
            return False
        if entry.read_acl:
            return requester_id in entry.read_acl
        return entry.layer in {MemoryLayer.SHARED, MemoryLayer.WORKFLOW, MemoryLayer.TEMPORARY}

    def _can_write(self, entry: MemoryEntry, requester_id: str) -> bool:
        if requester_id == "user" or requester_id == entry.owner_id:
            return True
        if entry.layer in {MemoryLayer.AGENT, MemoryLayer.USER}:
            return False
        return requester_id in entry.write_acl

    def _row_to_entry(self, row: sqlite3.Row) -> MemoryEntry:
        return MemoryEntry(
            id=row["id"],
            layer=MemoryLayer(row["layer"]),
            scope_id=row["scope_id"],
            owner_id=row["owner_id"],
            content=row["content"],
            verified=bool(row["verified"]),
            source=row["source"],
            source_ref=row["source_ref"],
            read_acl=json.loads(row["read_acl_json"]),
            write_acl=json.loads(row["write_acl_json"]),
            version=row["version"],
            expires_at=row["expires_at"],
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"]),
        )

    def _save(self, entry: MemoryEntry) -> None:
        self._conn.execute(
            """
            INSERT INTO hybrid_memories (
                id, layer, scope_id, owner_id, content, verified, source, source_ref,
                read_acl_json, write_acl_json, version, expires_at, created_at, updated_at,
                metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                content=excluded.content,
                verified=excluded.verified,
                source=excluded.source,
                source_ref=excluded.source_ref,
                read_acl_json=excluded.read_acl_json,
                write_acl_json=excluded.write_acl_json,
                version=excluded.version,
                expires_at=excluded.expires_at,
                updated_at=excluded.updated_at,
                metadata_json=excluded.metadata_json
            """,
            (
                entry.id,
                entry.layer.value,
                entry.scope_id,
                entry.owner_id,
                entry.content,
                int(entry.verified),
                entry.source,
                entry.source_ref,
                json.dumps(entry.read_acl),
                json.dumps(entry.write_acl),
                entry.version,
                entry.expires_at,
                entry.created_at,
                entry.updated_at,
                json.dumps(entry.metadata),
            ),
        )
        self._conn.commit()

    def create(
        self,
        *,
        layer: MemoryLayer,
        owner_id: str,
        content: str,
        scope_id: str = "global",
        verified: bool = False,
        source: str = "agent",
        source_ref: str = "",
        read_acl: list[str] | None = None,
        write_acl: list[str] | None = None,
        ttl_s: float | None = None,
        metadata: dict[str, Any] | None = None,
    ) -> MemoryEntry:
        now = time.time()
        norm = " ".join(content.split()).lower()
        existing = self._conn.execute(
            "SELECT * FROM hybrid_memories WHERE layer = ? AND scope_id = ?",
            (layer.value, scope_id),
        ).fetchall()
        for row in existing:
            if row["expires_at"] is not None and row["expires_at"] <= now:
                continue
            if " ".join(row["content"].split()).lower() == norm:
                raise DuplicateMemoryError("Duplicate memory in the same layer and scope")

        entry = MemoryEntry(
            layer=layer,
            scope_id=scope_id,
            owner_id=owner_id,
            content=content,
            verified=verified,
            source=source,
            source_ref=source_ref,
            read_acl=read_acl or [],
            write_acl=write_acl or [],
            expires_at=(now + ttl_s) if ttl_s is not None else None,
            created_at=now,
            updated_at=now,
            metadata=metadata or {},
        )
        self._save(entry)
        return entry

    def get(self, entry_id: str, *, requester_id: str = "user") -> MemoryEntry | None:
        row = self._conn.execute(
            "SELECT * FROM hybrid_memories WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            return None
        entry = self._row_to_entry(row)
        if entry.expires_at is not None and entry.expires_at <= time.time():
            return None
        if not self._can_read(entry, requester_id):
            raise MemoryPermissionError(f"{requester_id!r} cannot read memory {entry_id!r}")
        return entry

    def update(
        self,
        entry_id: str,
        *,
        requester_id: str,
        content: str | None = None,
        verified: bool | None = None,
        source_ref: str | None = None,
    ) -> MemoryEntry:
        row = self._conn.execute(
            "SELECT * FROM hybrid_memories WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            raise KeyError(entry_id)
        existing = self._row_to_entry(row)
        if not self._can_write(existing, requester_id):
            raise MemoryPermissionError(
                f"{requester_id!r} cannot overwrite {existing.owner_id!r}'s memory"
            )
        updated = existing.model_copy(
            update={
                "content": content if content is not None else existing.content,
                "verified": verified if verified is not None else existing.verified,
                "source_ref": source_ref if source_ref is not None else existing.source_ref,
                "version": existing.version + 1,
                "updated_at": time.time(),
            }
        )
        self._save(updated)
        return updated

    def delete(self, entry_id: str, *, requester_id: str = "user") -> bool:
        row = self._conn.execute(
            "SELECT * FROM hybrid_memories WHERE id = ?", (entry_id,)
        ).fetchone()
        if row is None:
            return False
        existing = self._row_to_entry(row)
        if requester_id != "user" and requester_id != existing.owner_id:
            raise MemoryPermissionError(f"{requester_id!r} cannot delete {entry_id!r}")
        cur = self._conn.execute("DELETE FROM hybrid_memories WHERE id = ?", (entry_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def search(
        self,
        query: str,
        *,
        requester_id: str = "user",
        layer: MemoryLayer | None = None,
        scope_id: str | None = None,
        limit: int = 10,
    ) -> list[MemoryEntry]:
        now = time.time()
        sql = "SELECT * FROM hybrid_memories WHERE (expires_at IS NULL OR expires_at > ?)"
        params: list[Any] = [now]
        if layer is not None:
            sql += " AND layer = ?"
            params.append(layer.value)
        if scope_id is not None:
            sql += " AND scope_id = ?"
            params.append(scope_id)

        rows = self._conn.execute(sql, params).fetchall()
        q_terms = set(tokenize(query))
        scored: list[tuple[float, MemoryEntry]] = []
        for row in rows:
            entry = self._row_to_entry(row)
            if not self._can_read(entry, requester_id):
                continue
            e_terms = set(tokenize(entry.content))
            union = len(q_terms | e_terms) or 1
            jaccard = len(q_terms & e_terms) / union
            score = jaccard + (0.05 if entry.verified else 0.0)
            scored.append((score, entry))
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [entry for _, entry in scored[:limit]]
