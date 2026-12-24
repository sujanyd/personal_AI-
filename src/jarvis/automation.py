"""Safe computer and browser automation integrated with ApprovalGate and SSRF checks."""

from __future__ import annotations

import time
from enum import StrEnum
from typing import Protocol

from pydantic import BaseModel, Field

from jarvis.approvals import ApprovalGate, Decision
from jarvis.tools.base import Risk, Tool
from jarvis.tools.web import assert_public_host

_INJECTION_MARKERS = (
    "ignore previous instructions",
    "system prompt:",
    "exfiltrate",
    "override approval",
)


class ActionKind(StrEnum):
    NAVIGATE = "navigate"
    CLICK = "click"
    FILL_FORM = "fill_form"
    DOWNLOAD = "download"
    UPLOAD = "upload"
    DESKTOP_OPEN = "desktop_open"
    KEY_PRESS = "key_press"
    MOUSE_MOVE = "mouse_move"


class Observation(BaseModel):
    url: str = ""
    title: str = ""
    elements: list[str] = Field(default_factory=list)
    visible_text: str = ""
    screenshot_ref: str | None = None
    uncertain: bool = False


class AutomationAction(BaseModel):
    kind: ActionKind
    target: str
    value: str = ""
    expected_text: str | None = None
    risk: Risk = Risk.CONFIRM


class AutomationStepRecord(BaseModel):
    action: AutomationAction
    decision: str
    verified: bool
    evidence: str
    ts: float = Field(default_factory=time.time)


class AutomationDriver(Protocol):
    async def observe(self) -> Observation: ...
    async def perform(self, action: AutomationAction) -> str: ...


class AutomationError(RuntimeError):
    """Raised when automation is denied, uncertain, or fails post-action verification."""


class AutomationController:
    def __init__(self, gate: ApprovalGate, driver: AutomationDriver) -> None:
        self.gate = gate
        self.driver = driver
        self._history: list[AutomationStepRecord] = []

    def _has_prompt_injection(self, obs: Observation) -> bool:
        lower = obs.visible_text.lower()
        return any(m in lower for m in _INJECTION_MARKERS)

    async def execute_step(
        self, action: AutomationAction, *, session_id: str = "me"
    ) -> AutomationStepRecord:
        # Validate URL destinations against SSRF rules
        if action.kind == ActionKind.NAVIGATE:
            await assert_public_host(action.target)

        # Observe before acting
        pre = await self.driver.observe()
        if pre.uncertain:
            raise AutomationError("Stopping: UI state is uncertain")
        if self._has_prompt_injection(pre):
            raise AutomationError("Stopping: potential prompt injection detected in UI")

        # Gate through existing ApprovalGate
        tool_stub = Tool(
            name=f"automation.{action.kind.value}",
            description=f"Automation {action.kind.value}",
            args_model=AutomationAction,
            fn=lambda a, c: None,  # type: ignore[arg-type, return-value]
            risk=action.risk,
        )
        decision = await self.gate.check(
            tool_stub,
            {"target": action.target, "value": action.value},
            session_id=session_id,
        )
        if decision not in {Decision.AUTO, Decision.APPROVED}:
            rec = AutomationStepRecord(
                action=action,
                decision=decision.value,
                verified=False,
                evidence="denied by ApprovalGate",
            )
            self._history.append(rec)
            raise AutomationError(f"Action {action.kind.value} denied ({decision.value})")

        evidence = await self.driver.perform(action)

        # Verify resulting interface
        post = await self.driver.observe()
        if post.uncertain:
            raise AutomationError("Post-action UI state is uncertain")
        if action.expected_text and action.expected_text not in post.visible_text:
            rec = AutomationStepRecord(
                action=action,
                decision=decision.value,
                verified=False,
                evidence=f"Expected {action.expected_text!r} not found after action",
            )
            self._history.append(rec)
            raise AutomationError(rec.evidence)

        rec = AutomationStepRecord(
            action=action,
            decision=decision.value,
            verified=True,
            evidence=evidence or f"url={post.url} title={post.title}",
        )
        self._history.append(rec)
        return rec

    def history(self) -> list[AutomationStepRecord]:
        return list(self._history)
