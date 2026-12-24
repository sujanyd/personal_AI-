"""Controlled direct communication bus between specialized J.A.R.V.I.S. agents."""

from __future__ import annotations

import time

from jarvis.agents import AgentRegistry, AgentStatus
from jarvis.comms.models import AgentMessage, CommPolicy, EvidenceItem, MessageKind
from jarvis.events import EventBus

COORDINATOR_ID = "coordinator"


class CommunicationError(ValueError):
    """Raised when an inter-agent message violates policy, permissions, or loop limits."""


def _estimate_tokens(text: str) -> int:
    return max(1, len(text.split()))


class AgentCommBus:
    def __init__(
        self,
        registry: AgentRegistry,
        event_bus: EventBus | None = None,
        policy: CommPolicy | None = None,
    ) -> None:
        self.registry = registry
        self.event_bus = event_bus
        self.policy = policy or CommPolicy()
        self._history: list[AgentMessage] = []

    def _validate_participant(self, agent_id: str) -> None:
        if agent_id == COORDINATOR_ID:
            return
        agent = self.registry.get(agent_id)
        if agent is None:
            raise CommunicationError(f"Unknown agent {agent_id!r}")
        if not agent.active or agent.status == AgentStatus.TERMINATED:
            raise CommunicationError(f"Agent {agent.name!r} is inactive or terminated")

    def _check_limits(self, msg: AgentMessage) -> None:
        if msg.token_count > self.policy.max_tokens_per_message:
            raise CommunicationError(
                f"Message exceeds token limit ({msg.token_count} > "
                f"{self.policy.max_tokens_per_message})"
            )

        if msg.workflow_id is not None:
            wf_msgs = [m for m in self._history if m.workflow_id == msg.workflow_id]
            if len(wf_msgs) >= self.policy.max_messages_per_workflow:
                raise CommunicationError(
                    f"Workflow {msg.workflow_id!r} reached max messages "
                    f"({self.policy.max_messages_per_workflow})"
                )

        # Prevent repeated identical requests within dedupe_window_s
        now = msg.ts
        for prev in reversed(self._history):
            if now - prev.ts > self.policy.dedupe_window_s:
                break
            if (
                prev.sender_id == msg.sender_id
                and prev.recipient_id == msg.recipient_id
                and prev.kind == msg.kind
                and prev.content.strip() == msg.content.strip()
            ):
                raise CommunicationError("Repeated identical message blocked by dedupe policy")

        # Prevent infinite ping-pong loops between two agents
        pair = {msg.sender_id, msg.recipient_id}
        consecutive = 0
        for prev in reversed(self._history):
            if prev.workflow_id != msg.workflow_id:
                continue
            if {prev.sender_id, prev.recipient_id} == pair:
                consecutive += 1
            else:
                break
        if consecutive >= self.policy.max_ping_pong_turns:
            raise CommunicationError(
                f"Infinite loop detected between {msg.sender_id!r} and {msg.recipient_id!r}"
            )

    def _check_conflicts(self, msg: AgentMessage) -> None:
        lower = msg.content.lower()
        if msg.sender_id != COORDINATOR_ID and (
            "grant permission" in lower or "override permission" in lower
        ):
            raise CommunicationError("Agents cannot modify permissions")

    def send(
        self,
        *,
        sender_id: str,
        recipient_id: str,
        kind: MessageKind,
        content: str,
        evidence: list[EvidenceItem] | None = None,
        workflow_id: str | None = None,
        task_id: str | None = None,
        reply_to: str | None = None,
    ) -> AgentMessage:
        if sender_id == recipient_id:
            raise CommunicationError("An agent cannot send a message to itself")
        self._validate_participant(sender_id)
        self._validate_participant(recipient_id)

        msg = AgentMessage(
            sender_id=sender_id,
            recipient_id=recipient_id,
            kind=kind,
            content=content,
            evidence=evidence or [],
            workflow_id=workflow_id,
            task_id=task_id,
            reply_to=reply_to,
            token_count=_estimate_tokens(content),
            ts=time.time(),
        )
        self._check_limits(msg)
        self._check_conflicts(msg)
        self._history.append(msg)

        if self.event_bus is not None:
            self.event_bus.emit(
                "agent.message",
                workflow_id=workflow_id,
                task_id=task_id,
                sender_id=sender_id,
                recipient_id=recipient_id,
                kind=kind.value,
                message_id=msg.id,
            )
        return msg

    def intervene(
        self,
        *,
        recipient_id: str,
        content: str,
        workflow_id: str | None = None,
        task_id: str | None = None,
    ) -> AgentMessage:
        return self.send(
            sender_id=COORDINATOR_ID,
            recipient_id=recipient_id,
            kind=MessageKind.COORDINATOR_INTERVENTION,
            content=content,
            workflow_id=workflow_id,
            task_id=task_id,
        )

    def history(
        self, *, workflow_id: str | None = None, agent_id: str | None = None
    ) -> list[AgentMessage]:
        items = self._history
        if workflow_id is not None:
            items = [m for m in items if m.workflow_id == workflow_id]
        if agent_id is not None:
            items = [m for m in items if agent_id in (m.sender_id, m.recipient_id)]
        return list(items)
