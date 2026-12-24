"""Tests for the extensible, scoped integration system."""

from __future__ import annotations

import pytest

from jarvis.approvals import ApprovalGate
from jarvis.config import ApprovalMode
from jarvis.events import EventBus
from jarvis.integrations import (
    ConnectionStatus,
    IntegrationError,
    IntegrationRegistry,
    IntegrationSpec,
    IntegrationTool,
)
from jarvis.tools.base import Risk


async def test_integration_connect_scope_enforcement_and_revocation():
    reg = IntegrationRegistry()
    reg.register(
        IntegrationSpec(
            id="github",
            name="GitHub",
            auth_type="oauth2",
            available_scopes=["repo:read", "repo:write"],
            tools=[
                IntegrationTool(
                    name="list_issues",
                    description="List issues",
                    required_scope="repo:read",
                    risk=Risk.SAFE,
                ),
                IntegrationTool(
                    name="create_issue",
                    description="Create issue",
                    required_scope="repo:write",
                    risk=Risk.CONFIRM,
                ),
            ],
        )
    )

    # Connect with read-only scope
    conn = reg.connect("github", token="gho_secret_token", scopes=["repo:read"], oauth_refresh=True)
    assert conn.status == ConnectionStatus.CONNECTED
    assert [t.name for t in reg.discover_tools("github")] == ["list_issues"]

    bus = EventBus()
    gate = ApprovalGate(bus, mode=ApprovalMode.AUTO)

    async def handler(tool_name: str, args: dict) -> str:
        return f"ok:{tool_name}"

    assert (
        await reg.execute("github", "list_issues", {}, gate=gate, handler=handler)
        == "ok:list_issues"
    )

    # Missing scope is blocked
    with pytest.raises(IntegrationError, match="Missing scope"):
        await reg.execute("github", "create_issue", {}, gate=gate, handler=handler)

    # Rate limit handling
    reg.set_rate_limited("github", retry_after_s=60.0)
    with pytest.raises(IntegrationError, match="rate-limited"):
        await reg.execute("github", "list_issues", {}, gate=gate, handler=handler)

    # Revocation clears access and secret
    revoked = reg.revoke("github")
    assert revoked.status == ConnectionStatus.REVOKED
    assert reg.discover_tools("github") == []
    assert len(reg.audit_log()) >= 4
