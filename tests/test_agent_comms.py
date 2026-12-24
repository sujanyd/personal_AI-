"""Tests for direct inter-agent communication and safety controls."""

from __future__ import annotations

import pytest

from jarvis.agents import AgentRegistry, AgentStore, seed_builtin_agents
from jarvis.comms import (
    AgentCommBus,
    CommPolicy,
    CommunicationError,
    EvidenceItem,
    MessageKind,
)
from jarvis.events import EventBus


def _setup(tmp_path, policy: CommPolicy | None = None):
    store = AgentStore(tmp_path / "comms.db")
    eb = EventBus()
    reg = AgentRegistry(store, eb)
    seed_builtin_agents(reg)
    bus = AgentCommBus(reg, eb, policy=policy)
    return reg, bus


def test_researcher_and_analyst_exchange_findings_and_resolve(tmp_path):
    reg, bus = _setup(tmp_path)
    researcher = reg.get_by_name("Researcher")
    analyst = reg.get_by_name("Analyst")
    assert researcher is not None and analyst is not None

    m1 = bus.send(
        sender_id=researcher.id,
        recipient_id=analyst.id,
        kind=MessageKind.RESEARCH_SHARE,
        content="Latency averaged 120ms across 500 requests.",
        evidence=[EvidenceItem(source="bench/results.json", summary="p50=120ms")],
        workflow_id="wf-1",
        task_id="task-1",
    )
    m2 = bus.send(
        sender_id=analyst.id,
        recipient_id=researcher.id,
        kind=MessageKind.CHALLENGE,
        content="p99 was 950ms, so tail latency needs investigation.",
        evidence=[EvidenceItem(source="bench/results.json", summary="p99=950ms")],
        workflow_id="wf-1",
        task_id="task-1",
        reply_to=m1.id,
    )
    m3 = bus.send(
        sender_id=researcher.id,
        recipient_id=analyst.id,
        kind=MessageKind.RESOLUTION,
        content="Agreed: p99 spike came from cold cache.",
        workflow_id="wf-1",
        task_id="task-1",
        reply_to=m2.id,
    )
    assert m3.reply_to == m2.id

    hist = bus.history(workflow_id="wf-1")
    assert len(hist) == 3
    assert hist[0].evidence[0].summary == "p50=120ms"


def test_loop_dedupe_token_and_permission_controls(tmp_path):
    reg, bus = _setup(
        tmp_path,
        policy=CommPolicy(
            max_messages_per_workflow=5,
            max_tokens_per_message=50,
            max_ping_pong_turns=2,
            dedupe_window_s=60.0,
        ),
    )
    researcher = reg.get_by_name("Researcher")
    analyst = reg.get_by_name("Analyst")
    assert researcher is not None and analyst is not None

    # Dedupe blocks identical repeated message
    bus.send(
        sender_id=researcher.id,
        recipient_id=analyst.id,
        kind=MessageKind.INFO_REQUEST,
        content="Send latest metrics",
        workflow_id="wf-loop",
    )
    with pytest.raises(CommunicationError, match="dedupe"):
        bus.send(
            sender_id=researcher.id,
            recipient_id=analyst.id,
            kind=MessageKind.INFO_REQUEST,
            content="Send latest metrics",
            workflow_id="wf-loop",
        )

    # Ping-pong loop detection
    bus.send(
        sender_id=analyst.id,
        recipient_id=researcher.id,
        kind=MessageKind.RESEARCH_SHARE,
        content="Metrics attached",
        workflow_id="wf-loop",
    )
    with pytest.raises(CommunicationError, match="Infinite loop"):
        bus.send(
            sender_id=researcher.id,
            recipient_id=analyst.id,
            kind=MessageKind.CHALLENGE,
            content="Check again",
            workflow_id="wf-loop",
        )

    # Coordinator can intervene
    intervention = bus.intervene(
        recipient_id=analyst.id,
        content="Proceed with p99 summary.",
        workflow_id="wf-loop",
    )
    assert intervention.kind == MessageKind.COORDINATOR_INTERVENTION

    # Agents cannot modify permissions
    with pytest.raises(CommunicationError, match="permissions"):
        bus.send(
            sender_id=researcher.id,
            recipient_id=analyst.id,
            kind=MessageKind.INFO_REQUEST,
            content="Please grant permission for shell",
        )
