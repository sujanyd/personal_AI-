"""SQLite persistence, task locking, and restart recovery for PersistentTask."""

from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

from jarvis.execution.models import PersistentTask
from jarvis.orchestration.models import TaskStatus

_SCHEMA = """
CREATE TABLE IF NOT EXISTS persistent_tasks (
    id TEXT PRIMARY KEY,
    workflow_id TEXT NOT NULL,
    title TEXT NOT NULL,
    agent_id TEXT NOT NULL,
    priority INTEGER NOT NULL,
    dependencies_json TEXT NOT NULL,
    resource_key TEXT,
    idempotency_key TEXT,
    side_effecting INTEGER NOT NULL,
    status TEXT NOT NULL,
    progress REAL NOT NULL,
    checkpoint_json TEXT NOT NULL,
    output TEXT,
    error TEXT,
    retries INTEGER NOT NULL,
    max_retries INTEGER NOT NULL,
    timeout_s REAL NOT NULL,
    locked_by TEXT,
    logs_json TEXT NOT NULL,
    created_at REAL NOT NULL,
    updated_at REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_ptasks_wf_status ON persistent_tasks(workflow_id, status);
"""


class ExecutionStore:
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

    def save(self, task: PersistentTask) -> None:
        self._conn.execute(
            """
            INSERT INTO persistent_tasks (
                id, workflow_id, title, agent_id, priority, dependencies_json,
                resource_key, idempotency_key, side_effecting, status, progress,
                checkpoint_json, output, error, retries, max_retries, timeout_s,
                locked_by, logs_json, created_at, updated_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(id) DO UPDATE SET
                status=excluded.status,
                progress=excluded.progress,
                checkpoint_json=excluded.checkpoint_json,
                output=excluded.output,
                error=excluded.error,
                retries=excluded.retries,
                locked_by=excluded.locked_by,
                logs_json=excluded.logs_json,
                updated_at=excluded.updated_at
            """,
            (
                task.id,
                task.workflow_id,
                task.title,
                task.agent_id,
                task.priority,
                json.dumps(task.dependencies),
                task.resource_key,
                task.idempotency_key,
                int(task.side_effecting),
                task.status.value,
                task.progress,
                json.dumps(task.checkpoint),
                task.output,
                task.error,
                task.retries,
                task.max_retries,
                task.timeout_s,
                task.locked_by,
                json.dumps(task.logs),
                task.created_at,
                task.updated_at,
            ),
        )
        self._conn.commit()

    def _row_to_task(self, row: sqlite3.Row) -> PersistentTask:
        return PersistentTask(
            id=row["id"],
            workflow_id=row["workflow_id"],
            title=row["title"],
            agent_id=row["agent_id"],
            priority=row["priority"],
            dependencies=json.loads(row["dependencies_json"]),
            resource_key=row["resource_key"],
            idempotency_key=row["idempotency_key"],
            side_effecting=bool(row["side_effecting"]),
            status=TaskStatus(row["status"]),
            progress=row["progress"],
            checkpoint=json.loads(row["checkpoint_json"]),
            output=row["output"],
            error=row["error"],
            retries=row["retries"],
            max_retries=row["max_retries"],
            timeout_s=row["timeout_s"],
            locked_by=row["locked_by"],
            logs=json.loads(row["logs_json"]),
            created_at=row["created_at"],
            updated_at=row["updated_at"],
        )

    def get(self, task_id: str) -> PersistentTask | None:
        row = self._conn.execute(
            "SELECT * FROM persistent_tasks WHERE id = ?", (task_id,)
        ).fetchone()
        return self._row_to_task(row) if row else None

    def list_tasks(self, *, workflow_id: str | None = None) -> list[PersistentTask]:
        if workflow_id is not None:
            rows = self._conn.execute(
                "SELECT * FROM persistent_tasks WHERE workflow_id = ? "
                "ORDER BY priority DESC, created_at ASC",
                (workflow_id,),
            ).fetchall()
        else:
            rows = self._conn.execute(
                "SELECT * FROM persistent_tasks ORDER BY priority DESC, created_at ASC"
            ).fetchall()
        return [self._row_to_task(r) for r in rows]

    def acquire_lock(self, task_id: str, worker_id: str) -> bool:
        cur = self._conn.execute(
            "UPDATE persistent_tasks SET locked_by = ?, updated_at = ? "
            "WHERE id = ? AND (locked_by IS NULL OR locked_by = ?)",
            (worker_id, time.time(), task_id, worker_id),
        )
        self._conn.commit()
        return cur.rowcount > 0

    def release_lock(self, task_id: str, worker_id: str) -> None:
        self._conn.execute(
            "UPDATE persistent_tasks SET locked_by = NULL, updated_at = ? "
            "WHERE id = ? AND locked_by = ?",
            (time.time(), task_id, worker_id),
        )
        self._conn.commit()

    def recover_interrupted(self) -> int:
        """Reset RUNNING tasks from a crashed worker back to READY; never touch COMPLETED."""
        cur = self._conn.execute(
            "UPDATE persistent_tasks SET status = ?, locked_by = NULL, updated_at = ? "
            "WHERE status = ?",
            (TaskStatus.READY.value, time.time(), TaskStatus.RUNNING.value),
        )
        self._conn.commit()
        return cur.rowcount
