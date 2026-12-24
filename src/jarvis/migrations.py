"""Idempotent SQLite schema migration runner for safe upgrades without data loss."""

from __future__ import annotations

import sqlite3
import time
from collections.abc import Callable
from pathlib import Path

MigrationFn = Callable[[sqlite3.Connection], None]

MIGRATIONS: list[tuple[int, str, MigrationFn]] = [
    (
        1,
        "ensure_schema_migrations_table",
        lambda conn: None,
    ),
]


def run_migrations(db_path: str | Path) -> list[int]:
    """Apply any pending SQLite migrations in order. Returns applied version numbers."""
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path_str)
    try:
        conn.execute(
            "CREATE TABLE IF NOT EXISTS schema_migrations ("
            "version INTEGER PRIMARY KEY, name TEXT NOT NULL, applied_at REAL NOT NULL)"
        )
        applied = {
            row[0] for row in conn.execute("SELECT version FROM schema_migrations").fetchall()
        }
        newly_applied: list[int] = []
        for version, name, fn in MIGRATIONS:
            if version in applied:
                continue
            fn(conn)
            conn.execute(
                "INSERT INTO schema_migrations (version, name, applied_at) VALUES (?, ?, ?)",
                (version, name, time.time()),
            )
            conn.commit()
            newly_applied.append(version)
        return newly_applied
    finally:
        conn.close()
