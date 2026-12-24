"""Tests for controlled, measurable, and reversible self-improvement."""

from __future__ import annotations

import pytest

from jarvis.agents import AgentConfig, AgentRegistry, AgentStore, ModelConfig, seed_builtin_agents
from jarvis.improvement import ExecutionOutcome, ProposalStatus, SelfImprovementManager


def test_self_improvement_lifecycle_approval_and_rollback(tmp_path):
    store = AgentStore(tmp_path / "imp.db")
    reg = AgentRegistry(store)
    seed_builtin_agents(reg)
    mgr = SelfImprovementManager(reg)

    researcher = reg.get_by_name("Researcher")
    assert researcher is not None

    # Record outcomes & detect patterns
    mgr.record_outcome(
        ExecutionOutcome(agent_id=researcher.id, task_title="T1", ok=False, error_kind="rate_limit")
    )
    mgr.record_outcome(
        ExecutionOutcome(agent_id=researcher.id, task_title="T2", ok=False, error_kind="rate_limit")
    )
    mgr.record_outcome(
        ExecutionOutcome(agent_id=researcher.id, task_title="T3", strategy="wiki_first", ok=True)
    )
    patterns = mgr.analyze_patterns(researcher.id)
    assert "rate_limit" in patterns["repeated_failures"]
    assert "wiki_first" in patterns["successful_strategies"]

    # Cannot modify permissions
    with pytest.raises(PermissionError):
        mgr.propose(
            agent_id=researcher.id,
            target_field="permissions",
            proposed_value={},
            expected_benefits="bypass",
            risks="high",
        )

    # Propose model upgrade
    new_model = ModelConfig(model="gemini-helium", effort="high")
    prop = mgr.propose(
        agent_id=researcher.id,
        target_field="model_config_spec",
        proposed_value=new_model,
        expected_benefits="Higher synthesis accuracy",
        risks="Slightly higher latency",
    )

    # Cannot apply before isolated testing or without user approval
    with pytest.raises(ValueError, match="evaluated in isolation"):
        mgr.apply(prop.id, approved_by="user")

    def evaluator(cfg: AgentConfig) -> dict[str, float]:
        return {"accuracy": 0.92 if cfg.model_config_spec.model == "gemini-helium" else 0.78}

    tested = mgr.evaluate_in_isolation(prop.id, evaluator)
    assert tested.tested_in_isolation is True
    assert tested.before_metrics["accuracy"] == 0.78
    assert tested.after_metrics["accuracy"] == 0.92
    # Live agent is untouched until approved
    assert reg.get(researcher.id).model_config_spec.model == "gemini-3.5-flash-lite"

    with pytest.raises(PermissionError):
        mgr.apply(prop.id, approved_by=researcher.id)

    applied = mgr.apply(prop.id, approved_by="user")
    assert applied.status == ProposalStatus.APPLIED
    assert reg.get(researcher.id).model_config_spec.model == "gemini-helium"

    # Rollback restores previous configuration
    rolled = mgr.rollback(prop.id, requested_by="user")
    assert rolled.status == ProposalStatus.ROLLED_BACK
    assert reg.get(researcher.id).model_config_spec.model == "gemini-3.5-flash-lite"
    assert len(mgr.history(researcher.id)) == 1
    store.close()
