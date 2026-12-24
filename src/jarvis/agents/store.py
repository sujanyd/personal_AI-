"""SQLite persistence for agent configurations and lifecycle events."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from jarvis.agents.models import (
    AgentConfig,
    AgentKind,
    AgentLifecycleEvent,
    AgentStatus,
    MemoryAccess,
    ModelConfig,
    PermissionBoundary,
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS agents (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL UNIQUE,
    role TEXT NOT NULL,
    responsibilities_json TEXT NOT NULL,
    capabilities_json TEXT NOT NULL,
    kind TEXT NOT NULL,
    tools_json TEXT NOT NULL,
    model_config_json TEXT NOT NULL,
    memory_access_json TEXT NOT NULL,
    permissions_json TEXT NOT NULL,
    status TEXT NOT NULL,
    active INTEGER NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL,
    metadata_json TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS agent_lifecycle_events (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    event_type TEXT NOT NULL,
    from_status TEXT,
    to_status TEXT,
    detail TEXT NOT NULL,
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_agent_events_agent_ts
    ON agent_lifecycle_events(agent_id, ts);
"""


class AgentStore:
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

    def save_agent(self, agent: AgentConfig) -> None:
        self._conn.execute(
            """
            INSERT INTO agents (
                id, name, role, responsibilities_json, capabilities_json, kind,
                tools_json, model_config_json, memory_access_json, permissions_json,
                status, active, created_at, updated_at, metadata_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                name=excluded.name,
                role=excluded.role,
                responsibilities_json=excluded.responsibilities_json,
                capabilities_json=excluded.capabilities_json,
                kind=excluded.kind,
                tools_json=excluded.tools_json,
                model_config_json=excluded.model_config_json,
                memory_access_json=excluded.memory_access_json,
                permissions_json=excluded.permissions_json,
                status=excluded.status,
                active=excluded.active,
                updated_at=excluded.updated_at,
                metadata_json=excluded.metadata_json
            """,
            (
                agent.id,
                agent.name,
                agent.role,
                json.dumps(agent.responsibilities),
                json.dumps(agent.capabilities),
                agent.kind.value,
                json.dumps(agent.tools),
                agent.model_config_spec.model_dump_json(),
                agent.memory_access.model_dump_json(),
                agent.permissions.model_dump_json(),
                agent.status.value,
                int(agent.active),
                agent.created_at,
                agent.updated_at,
                json.dumps(agent.metadata),
            ),
        )
        self._conn.commit()

    def _row_to_agent(self, row: sqlite3.Row) -> AgentConfig:
        return AgentConfig(
            id=row["id"],
            name=row["name"],
            role=row["role"],
            responsibilities=json.loads(row["responsibilities_json"]),
            capabilities=json.loads(row["capabilities_json"]),
            kind=AgentKind(row["kind"]),
            tools=json.loads(row["tools_json"]),
            model_config_spec=ModelConfig.model_validate_json(row["model_config_json"]),
            memory_access=MemoryAccess.model_validate_json(row["memory_access_json"]),
            permissions=PermissionBoundary.model_validate_json(row["permissions_json"]),
            status=AgentStatus(row["status"]),
            active=bool(row["active"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
            metadata=json.loads(row["metadata_json"]),
        )

    def get_agent(self, agent_id: str) -> AgentConfig | None:
        row = self._conn.execute("SELECT * FROM agents WHERE id = ?", (agent_id,)).fetchone()
        return self._row_to_agent(row) if row else None

    def get_agent_by_name(self, name: str) -> AgentConfig | None:
        row = self._conn.execute(
            "SELECT * FROM agents WHERE lower(name) = lower(?)", (name,)
        ).fetchone()
        return self._row_to_agent(row) if row else None

    def list_agents(self, *, active_only: bool = False) -> list[AgentConfig]:
        query = "SELECT * FROM agents"
        if active_only:
            query += " WHERE active = 1"
        query += " ORDER BY created_at ASC, name ASC"
        rows = self._conn.execute(query).fetchall()
        return [self._row_to_agent(r) for r in rows]

    def delete_agent(self, agent_id: str) -> bool:
        cur = self._conn.execute("DELETE FROM agents WHERE id = ?", (agent_id,))
        self._conn.commit()
        return cur.rowcount > 0

    def record_event(self, event: AgentLifecycleEvent) -> None:
        self._conn.execute(
            """
            INSERT INTO agent_lifecycle_events (
                id, agent_id, event_type, from_status, to_status, detail, ts
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                event.id,
                event.agent_id,
                event.event_type,
                event.from_status.value if event.from_status else None,
                event.to_status.value if event.to_status else None,
                event.detail,
                event.ts,
            ),
        )
        self._conn.commit()

    def list_events(self, agent_id: str, limit: int = 100) -> list[AgentLifecycleEvent]:
        rows = self._conn.execute(
            """
            SELECT * FROM agent_lifecycle_events
            WHERE agent_id = ?
            ORDER BY ts ASC
            LIMIT ?
            """,
            (agent_id, limit),
        ).fetchall()
        return [
            AgentLifecycleEvent(
                id=r["id"],
                agent_id=r["agent_id"],
                event_type=r["event_type"],
                from_status=AgentStatus(r["from_status"]) if r["from_status"] else None,
                to_status=AgentStatus(r["to_status"]) if r["to_status"] else None,
                detail=r["detail"],
                ts=r["ts"],
            )
            for r in rows
        ]
