"""Tests for idempotent SQLite schema migrations."""

from __future__ import annotations

from jarvis.migrations import run_migrations


def test_migrations_are_idempotent(tmp_path):
    db_path = tmp_path / "mig.db"
    first = run_migrations(db_path)
    assert first == [1]
    second = run_migrations(db_path)
    assert second == []
