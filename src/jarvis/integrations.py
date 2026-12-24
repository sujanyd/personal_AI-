"""Extensible, optional-plugin integration system with scoped auth and ApprovalGate."""

from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from jarvis.approvals import ApprovalGate, Decision
from jarvis.tools.base import Risk, Tool

IntegrationHandler = Callable[[str, dict[str, Any]], Awaitable[str]]


class ConnectionStatus(StrEnum):
    DISCONNECTED = "disconnected"
    CONNECTED = "connected"
    RATE_LIMITED = "rate_limited"
    ERROR = "error"
    REVOKED = "revoked"


class IntegrationTool(BaseModel):
    name: str
    description: str
    required_scope: str
    risk: Risk = Risk.CONFIRM


class IntegrationSpec(BaseModel):
    id: str
    name: str
    auth_type: str = "oauth2"
    available_scopes: list[str] = Field(default_factory=list)
    tools: list[IntegrationTool] = Field(default_factory=list)


class IntegrationConnection(BaseModel):
    integration_id: str
    status: ConnectionStatus = ConnectionStatus.DISCONNECTED
    granted_scopes: list[str] = Field(default_factory=list)
    oauth_refresh_available: bool = False
    rate_limit_reset_at: float | None = None
    connected_at: float | None = None


class IntegrationAuditEntry(BaseModel):
    integration_id: str
    tool_name: str
    allowed: bool
    detail: str
    ts: float = Field(default_factory=time.time)


class IntegrationError(RuntimeError):
    """Raised when an integration call is unauthorized, rate-limited, or disconnected."""


class IntegrationRegistry:
    def __init__(self) -> None:
        self._specs: dict[str, IntegrationSpec] = {}
        self._connections: dict[str, IntegrationConnection] = {}
        self._secrets: dict[str, str] = {}  # isolated; never exposed to agent memory
        self._audit: list[IntegrationAuditEntry] = []

    def register(self, spec: IntegrationSpec) -> IntegrationSpec:
        self._specs[spec.id] = spec
        self._connections.setdefault(spec.id, IntegrationConnection(integration_id=spec.id))
        return spec

    def connect(
        self,
        integration_id: str,
        *,
        token: str,
        scopes: list[str],
        oauth_refresh: bool = False,
    ) -> IntegrationConnection:
        spec = self._specs[integration_id]
        invalid = [s for s in scopes if s not in spec.available_scopes]
        if invalid:
            raise IntegrationError(f"Unsupported scopes for {integration_id}: {invalid}")
        self._secrets[integration_id] = token
        conn = IntegrationConnection(
            integration_id=integration_id,
            status=ConnectionStatus.CONNECTED,
            granted_scopes=list(scopes),
            oauth_refresh_available=oauth_refresh,
            connected_at=time.time(),
        )
        self._connections[integration_id] = conn
        self._audit.append(
            IntegrationAuditEntry(
                integration_id=integration_id,
                tool_name="*",
                allowed=True,
                detail=f"connected scopes={scopes}",
            )
        )
        return conn

    def revoke(self, integration_id: str) -> IntegrationConnection:
        self._secrets.pop(integration_id, None)
        conn = IntegrationConnection(
            integration_id=integration_id,
            status=ConnectionStatus.REVOKED,
            granted_scopes=[],
        )
        self._connections[integration_id] = conn
        self._audit.append(
            IntegrationAuditEntry(
                integration_id=integration_id,
                tool_name="*",
                allowed=True,
                detail="revoked",
            )
        )
        return conn

    def set_rate_limited(self, integration_id: str, retry_after_s: float) -> None:
        conn = self._connections[integration_id]
        conn.status = ConnectionStatus.RATE_LIMITED
        conn.rate_limit_reset_at = time.time() + retry_after_s

    def discover_tools(self, integration_id: str | None = None) -> list[IntegrationTool]:
        tools: list[IntegrationTool] = []
        for iid, spec in self._specs.items():
            if integration_id is not None and iid != integration_id:
                continue
            conn = self._connections.get(iid)
            if conn is None or conn.status != ConnectionStatus.CONNECTED:
                continue
            for t in spec.tools:
                if t.required_scope in conn.granted_scopes:
                    tools.append(t)
        return tools

    async def execute(
        self,
        integration_id: str,
        tool_name: str,
        args: dict[str, Any],
        *,
        gate: ApprovalGate,
        handler: IntegrationHandler,
        session_id: str = "me",
    ) -> str:
        spec = self._specs[integration_id]
        conn = self._connections[integration_id]
        if conn.status == ConnectionStatus.RATE_LIMITED:
            if conn.rate_limit_reset_at and time.time() < conn.rate_limit_reset_at:
                raise IntegrationError(f"{integration_id} is rate-limited")
            conn.status = ConnectionStatus.CONNECTED
        if conn.status != ConnectionStatus.CONNECTED:
            raise IntegrationError(f"{integration_id} is not connected ({conn.status.value})")

        tool_spec = next((t for t in spec.tools if t.name == tool_name), None)
        if tool_spec is None:
            raise IntegrationError(f"Unknown tool {tool_name!r} on {integration_id}")
        if tool_spec.required_scope not in conn.granted_scopes:
            self._audit.append(
                IntegrationAuditEntry(
                    integration_id=integration_id,
                    tool_name=tool_name,
                    allowed=False,
                    detail=f"missing scope {tool_spec.required_scope!r}",
                )
            )
            raise IntegrationError(f"Missing scope {tool_spec.required_scope!r}")

        stub = Tool(
            name=f"{integration_id}.{tool_name}",
            description=tool_spec.description,
            args_model=IntegrationTool,
            fn=lambda a, c: None,  # type: ignore[arg-type, return-value]
            risk=tool_spec.risk,
        )
        decision = await gate.check(stub, args, session_id=session_id)
        if decision not in {Decision.AUTO, Decision.APPROVED}:
            self._audit.append(
                IntegrationAuditEntry(
                    integration_id=integration_id,
                    tool_name=tool_name,
                    allowed=False,
                    detail=f"denied ({decision.value})",
                )
            )
            raise IntegrationError(f"Denied by ApprovalGate ({decision.value})")

        result = await handler(tool_name, args)
        self._audit.append(
            IntegrationAuditEntry(
                integration_id=integration_id,
                tool_name=tool_name,
                allowed=True,
                detail="executed",
            )
        )
        return result

    def audit_log(self) -> list[IntegrationAuditEntry]:
        return list(self._audit)
