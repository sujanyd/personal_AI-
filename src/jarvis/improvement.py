"""Controlled, measurable, and reversible self-improvement for J.A.R.V.I.S. agents."""

from __future__ import annotations

import time
import uuid
from collections import Counter
from collections.abc import Callable
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, Field

from jarvis.agents import AgentConfig, AgentRegistry

_FORBIDDEN_FIELDS = {"id", "permissions", "approval_mode", "active"}


class ProposalStatus(StrEnum):
    PROPOSED = "proposed"
    TESTED = "tested"
    APPLIED = "applied"
    REJECTED = "rejected"
    ROLLED_BACK = "rolled_back"


class ExecutionOutcome(BaseModel):
    agent_id: str
    task_title: str
    strategy: str = "default"
    ok: bool
    duration_ms: float = 0.0
    error_kind: str | None = None
    ts: float = Field(default_factory=time.time)


class ImprovementProposal(BaseModel):
    id: str = Field(default_factory=lambda: f"imp-{uuid.uuid4().hex[:10]}")
    agent_id: str
    target_field: str
    proposed_value: Any
    expected_benefits: str
    risks: str
    before_metrics: dict[str, float] = Field(default_factory=dict)
    after_metrics: dict[str, float] = Field(default_factory=dict)
    tested_in_isolation: bool = False
    status: ProposalStatus = ProposalStatus.PROPOSED
    previous_snapshot: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)


class SelfImprovementManager:
    def __init__(self, registry: AgentRegistry) -> None:
        self.registry = registry
        self._outcomes: list[ExecutionOutcome] = []
        self._proposals: dict[str, ImprovementProposal] = {}

    def record_outcome(self, outcome: ExecutionOutcome) -> None:
        self._outcomes.append(outcome)

    def analyze_patterns(self, agent_id: str) -> dict[str, list[str]]:
        mine = [o for o in self._outcomes if o.agent_id == agent_id]
        failures = Counter(o.error_kind for o in mine if not o.ok and o.error_kind)
        successes = Counter(o.strategy for o in mine if o.ok)
        return {
            "repeated_failures": [k for k, v in failures.items() if v >= 2],
            "successful_strategies": [k for k, _ in successes.most_common(5)],
        }

    def propose(
        self,
        *,
        agent_id: str,
        target_field: str,
        proposed_value: Any,
        expected_benefits: str,
        risks: str,
    ) -> ImprovementProposal:
        if target_field in _FORBIDDEN_FIELDS:
            raise PermissionError(
                f"Agents cannot modify protected field {target_field!r} via self-improvement"
            )
        if self.registry.get(agent_id) is None:
            raise KeyError(agent_id)
        prop = ImprovementProposal(
            agent_id=agent_id,
            target_field=target_field,
            proposed_value=proposed_value,
            expected_benefits=expected_benefits,
            risks=risks,
        )
        self._proposals[prop.id] = prop
        return prop

    def evaluate_in_isolation(
        self,
        proposal_id: str,
        evaluator: Callable[[AgentConfig], dict[str, float]],
    ) -> ImprovementProposal:
        prop = self._proposals[proposal_id]
        live = self.registry.get(prop.agent_id)
        if live is None:
            raise KeyError(prop.agent_id)

        before = evaluator(live.model_copy(deep=True))
        isolated = live.model_copy(update={prop.target_field: prop.proposed_value}, deep=True)
        after = evaluator(isolated)

        prop.before_metrics = before
        prop.after_metrics = after
        prop.tested_in_isolation = True
        prop.status = ProposalStatus.TESTED
        prop.updated_at = time.time()
        return prop

    def apply(self, proposal_id: str, *, approved_by: str = "user") -> ImprovementProposal:
        if approved_by != "user":
            raise PermissionError("User approval is required before applying improvements")
        prop = self._proposals[proposal_id]
        if not prop.tested_in_isolation:
            raise ValueError("Proposal must be evaluated in isolation before applying")
        live = self.registry.get(prop.agent_id)
        if live is None:
            raise KeyError(prop.agent_id)

        prop.previous_snapshot = {prop.target_field: getattr(live, prop.target_field)}
        self.registry.update(prop.agent_id, **{prop.target_field: prop.proposed_value})
        prop.status = ProposalStatus.APPLIED
        prop.updated_at = time.time()
        return prop

    def rollback(self, proposal_id: str, *, requested_by: str = "user") -> ImprovementProposal:
        if requested_by != "user":
            raise PermissionError("Only the user can roll back an applied improvement")
        prop = self._proposals[proposal_id]
        if prop.status != ProposalStatus.APPLIED or not prop.previous_snapshot:
            raise ValueError("Proposal is not currently applied")
        self.registry.update(prop.agent_id, **prop.previous_snapshot)
        prop.status = ProposalStatus.ROLLED_BACK
        prop.updated_at = time.time()
        return prop

    def history(self, agent_id: str | None = None) -> list[ImprovementProposal]:
        items = list(self._proposals.values())
        if agent_id is not None:
            items = [p for p in items if p.agent_id == agent_id]
        return items
