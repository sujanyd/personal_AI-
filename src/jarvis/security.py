"""Security, granular permissions, credential protection, and audit logging."""

from __future__ import annotations

import json
import re
import sqlite3
import time
import uuid
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

_RISK_ORDER = {"safe": 0, "confirm": 1, "danger": 2}

_SECRET_PATTERNS = [
    re.compile(r"AIza[0-9A-Za-z\-_]{20,}"),
    re.compile(r"sk-[0-9A-Za-z\-_]{20,}"),
    re.compile(r"(?i)(bearer\s+)[0-9A-Za-z\-_\.]{16,}"),
    re.compile(r"(?i)(api_key|password|secret|token)\s*[:=]\s*['\"]?([^\s'\"]{6,})['\"]?"),
]


class SecurityViolationError(PermissionError):
    """Raised when an agent attempts to bypass permissions or escalate privileges."""


def redact_secrets(text: str) -> str:
    """Strip API keys, tokens, and passwords so secrets never appear in ordinary logs."""
    out = _SECRET_PATTERNS[0].sub("[REDACTED_GOOGLE_KEY]", text)
    out = _SECRET_PATTERNS[1].sub("[REDACTED_API_KEY]", out)
    out = _SECRET_PATTERNS[2].sub(r"\1[REDACTED_TOKEN]", out)
    out = _SECRET_PATTERNS[3].sub(r"\1=[REDACTED]", out)
    return out


class PermissionGrant(BaseModel):
    id: str = Field(default_factory=lambda: f"grant-{uuid.uuid4().hex[:10]}")
    agent_id: str
    tool_name: str = "*"
    resource_pattern: str = "*"
    max_risk: str = "safe"
    persistent: bool = False
    expires_at: float | None = None
    revoked: bool = False
    granted_by: str = "user"
    created_at: float = Field(default_factory=time.time)


class AuditEntry(BaseModel):
    id: str = Field(default_factory=lambda: f"audit-{uuid.uuid4().hex[:10]}")
    actor_id: str
    action: str
    resource: str
    allowed: bool
    reason: str
    ts: float = Field(default_factory=time.time)


_SCHEMA = """
CREATE TABLE IF NOT EXISTS security_grants (
    id TEXT PRIMARY KEY,
    agent_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    resource_pattern TEXT NOT NULL,
    max_risk TEXT NOT NULL,
    persistent INTEGER NOT NULL,
    expires_at REAL,
    revoked INTEGER NOT NULL,
    granted_by TEXT NOT NULL,
    created_at REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS security_audit_log (
    id TEXT PRIMARY KEY,
    actor_id TEXT NOT NULL,
    action TEXT NOT NULL,
    resource TEXT NOT NULL,
    allowed INTEGER NOT NULL,
    reason TEXT NOT NULL,
    ts REAL NOT NULL
);
"""


class SecurityManager:
    def __init__(
        self,
        path: str | Path,
        *,
        cloud_consent_required: bool = True,
        consented_providers: set[str] | None = None,
    ) -> None:
        self.path = str(path)
        if self.path != ":memory:":
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(self.path, check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._session_grants: list[PermissionGrant] = []
        self.cloud_consent_required = cloud_consent_required
        self.consented_providers: set[str] = consented_providers or set()

    def close(self) -> None:
        self._conn.close()

    def _audit(self, actor_id: str, action: str, resource: str, allowed: bool, reason: str) -> None:
        entry = AuditEntry(
            actor_id=actor_id,
            action=action,
            resource=redact_secrets(resource),
            allowed=allowed,
            reason=redact_secrets(reason),
        )
        self._conn.execute(
            "INSERT INTO security_audit_log (id, actor_id, action, resource, allowed, reason, ts) "
            "VALUES (?, ?, ?, ?, ?, ?, ?)",
            (
                entry.id,
                entry.actor_id,
                entry.action,
                entry.resource,
                int(entry.allowed),
                entry.reason,
                entry.ts,
            ),
        )
        self._conn.commit()

    def grant(
        self,
        *,
        agent_id: str,
        tool_name: str = "*",
        resource_pattern: str = "*",
        max_risk: str = "safe",
        persistent: bool = False,
        ttl_s: float | None = None,
        granted_by: str = "user",
    ) -> PermissionGrant:
        if granted_by != "user":
            self._audit(
                granted_by,
                "grant_permission",
                f"{agent_id}:{tool_name}",
                False,
                "Non-user attempted to grant permission",
            )
            raise SecurityViolationError("Only the user can grant permissions")

        now = time.time()
        g = PermissionGrant(
            agent_id=agent_id,
            tool_name=tool_name,
            resource_pattern=resource_pattern,
            max_risk=max_risk.lower(),
            persistent=persistent,
            expires_at=(now + ttl_s) if ttl_s is not None else None,
            granted_by=granted_by,
            created_at=now,
        )
        if persistent:
            self._conn.execute(
                "INSERT INTO security_grants (id, agent_id, tool_name, resource_pattern, max_risk, "
                "persistent, expires_at, revoked, granted_by, created_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    g.id,
                    g.agent_id,
                    g.tool_name,
                    g.resource_pattern,
                    g.max_risk,
                    1,
                    g.expires_at,
                    0,
                    g.granted_by,
                    g.created_at,
                ),
            )
            self._conn.commit()
        else:
            self._session_grants.append(g)

        self._audit(
            granted_by,
            "grant_permission",
            f"{agent_id}:{tool_name}:{resource_pattern}",
            True,
            f"Granted max_risk={max_risk} persistent={persistent}",
        )
        return g

    def revoke(self, grant_id: str, *, revoked_by: str = "user") -> bool:
        if revoked_by != "user":
            raise SecurityViolationError("Only the user can revoke permissions")
        for g in self._session_grants:
            if g.id == grant_id:
                g.revoked = True
                self._audit(
                    revoked_by, "revoke_permission", grant_id, True, "session grant revoked"
                )
                return True
        cur = self._conn.execute("UPDATE security_grants SET revoked = 1 WHERE id = ?", (grant_id,))
        self._conn.commit()
        if cur.rowcount > 0:
            self._audit(revoked_by, "revoke_permission", grant_id, True, "persistent grant revoked")
            return True
        return False

    def _persistent_grants(self, agent_id: str) -> list[PermissionGrant]:
        rows = self._conn.execute(
            "SELECT * FROM security_grants WHERE agent_id = ? AND revoked = 0", (agent_id,)
        ).fetchall()
        return [
            PermissionGrant(
                id=r["id"],
                agent_id=r["agent_id"],
                tool_name=r["tool_name"],
                resource_pattern=r["resource_pattern"],
                max_risk=r["max_risk"],
                persistent=bool(r["persistent"]),
                expires_at=r["expires_at"],
                revoked=bool(r["revoked"]),
                granted_by=r["granted_by"],
                created_at=r["created_at"],
            )
            for r in rows
        ]

    def authorize(
        self,
        *,
        agent_id: str,
        tool_name: str,
        risk: str = "safe",
        resource: str = "*",
    ) -> bool:
        now = time.time()
        grants = [
            g for g in self._session_grants if g.agent_id == agent_id and not g.revoked
        ] + self._persistent_grants(agent_id)

        req_risk = _RISK_ORDER.get(risk.lower(), 2)
        for g in grants:
            if g.expires_at is not None and g.expires_at <= now:
                continue
            if g.tool_name not in {"*", tool_name}:
                continue
            if g.resource_pattern != "*" and not resource.startswith(g.resource_pattern):
                continue
            if req_risk <= _RISK_ORDER.get(g.max_risk.lower(), 0):
                self._audit(agent_id, f"tool:{tool_name}", resource, True, f"matched {g.id}")
                return True

        self._audit(agent_id, f"tool:{tool_name}", resource, False, "no matching active grant")
        return False

    def check_cloud_consent(self, provider: str, *, sensitive: bool) -> bool:
        if not sensitive or not self.cloud_consent_required:
            return True
        allowed = provider in self.consented_providers
        self._audit(
            "system",
            "cloud_consent",
            provider,
            allowed,
            "consented" if allowed else "missing cloud consent for sensitive data",
        )
        return allowed

    def audit_log(self, limit: int = 100) -> list[AuditEntry]:
        rows = self._conn.execute(
            "SELECT * FROM security_audit_log ORDER BY ts ASC LIMIT ?", (limit,)
        ).fetchall()
        return [
            AuditEntry(
                id=r["id"],
                actor_id=r["actor_id"],
                action=r["action"],
                resource=r["resource"],
                allowed=bool(r["allowed"]),
                reason=r["reason"],
                ts=r["ts"],
            )
            for r in rows
        ]


def sanitize_payload(payload: dict[str, Any]) -> dict[str, Any]:
    """Return a copy of payload with any embedded secrets redacted."""
    return json.loads(redact_secrets(json.dumps(payload, default=str)))
