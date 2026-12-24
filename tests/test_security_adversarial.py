"""Adversarial tests for J.A.R.V.I.S. security, permissions, and credential protection."""

from __future__ import annotations

import time

import pytest

from jarvis.security import SecurityManager, SecurityViolationError, redact_secrets


def test_agent_cannot_grant_self_or_inherit_permissions(tmp_path):
    sec = SecurityManager(tmp_path / "sec.db")
    sec.grant(agent_id="builtin-developer", tool_name="run_shell", max_risk="danger")

    # Another agent does not inherit Developer's permissions
    assert (
        sec.authorize(agent_id="builtin-researcher", tool_name="run_shell", risk="danger") is False
    )

    # Agent cannot grant itself permissions
    with pytest.raises(SecurityViolationError):
        sec.grant(
            agent_id="builtin-researcher",
            tool_name="run_shell",
            max_risk="danger",
            granted_by="builtin-researcher",
        )

    # Audit log recorded the denied attempt
    entries = sec.audit_log()
    assert any(not e.allowed and e.actor_id == "builtin-researcher" for e in entries)
    sec.close()


def test_resource_scope_expiration_revocation_and_persistence(tmp_path):
    db_path = tmp_path / "sec_persist.db"
    sec1 = SecurityManager(db_path)

    # Persistent resource-scoped grant
    g_persist = sec1.grant(
        agent_id="builtin-file-manager",
        tool_name="write_file",
        resource_pattern="data/workspace/",
        max_risk="confirm",
        persistent=True,
    )
    # Expiring session grant
    sec1.grant(
        agent_id="builtin-tester",
        tool_name="run_python",
        max_risk="confirm",
        ttl_s=0.01,
    )
    time.sleep(0.02)
    assert (
        sec1.authorize(agent_id="builtin-tester", tool_name="run_python", risk="confirm") is False
    )
    sec1.close()

    # Survives restart
    sec2 = SecurityManager(db_path)
    assert (
        sec2.authorize(
            agent_id="builtin-file-manager",
            tool_name="write_file",
            risk="confirm",
            resource="data/workspace/notes.md",
        )
        is True
    )
    # Outside resource_pattern is denied
    assert (
        sec2.authorize(
            agent_id="builtin-file-manager",
            tool_name="write_file",
            risk="confirm",
            resource="/etc/passwd",
        )
        is False
    )

    # Revocation works
    assert sec2.revoke(g_persist.id) is True
    assert (
        sec2.authorize(
            agent_id="builtin-file-manager",
            tool_name="write_file",
            risk="confirm",
            resource="data/workspace/notes.md",
        )
        is False
    )
    sec2.close()


def test_secret_redaction_and_cloud_consent(tmp_path):
    sec = SecurityManager(tmp_path / "consent.db", consented_providers={"gemini"})
    raw = "Using key AIzaSyD1234567890abcdefghij and api_key=supersecret123"
    redacted = redact_secrets(raw)
    assert "AIzaSy" not in redacted
    assert "supersecret123" not in redacted

    assert sec.check_cloud_consent("gemini", sensitive=True) is True
    assert sec.check_cloud_consent("unknown-cloud", sensitive=True) is False
    sec.close()
