"""Objective analysis, task decomposition, dependency planning, and agent selection."""

from __future__ import annotations

from jarvis.agents import AgentConfig, AgentRegistry
from jarvis.orchestration.models import TaskSpec, TaskStatus, Workflow, WorkflowStatus

_CAPABILITY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("research", ("research", "search", "find", "investigate", "compare", "summarize")),
    ("planning", ("plan", "design", "roadmap", "architect", "break down")),
    ("coding", ("implement", "build", "code", "develop", "create", "refactor", "fix")),
    ("code_review", ("review", "audit", "inspect")),
    ("testing", ("test", "verify", "qa", "lint", "validate")),
    ("data_analysis", ("analyze", "analyse", "metrics", "benchmark", "data")),
    ("file_management", ("file", "folder", "directory", "organize", "document")),
    ("web_browsing", ("browser", "website", "url", "scrape", "navigate")),
]

_AMBIGUOUS_INPUTS = {"do it", "fix", "help", "run", "update", "change", "test"}


class ObjectivePlanner:
    def __init__(self, registry: AgentRegistry) -> None:
        self.registry = registry

    def is_ambiguous(self, objective: str) -> str | None:
        cleaned = objective.strip().lower()
        if len(cleaned) < 6 or cleaned in _AMBIGUOUS_INPUTS:
            return (
                f"Your objective {objective!r} is too brief. "
                "Please specify what outcome, files, or target you want."
            )
        return None

    def select_agent(self, capability: str) -> AgentConfig | None:
        matches = self.registry.find_by_capability(capability, active_only=True)
        if matches:
            return matches[0]
        active = self.registry.list(active_only=True)
        return active[0] if active else None

    def plan(self, objective: str) -> Workflow:
        wf = Workflow(objective=objective, status=WorkflowStatus.PLANNING)
        if question := self.is_ambiguous(objective):
            wf.status = WorkflowStatus.WAITING_CLARIFICATION
            wf.clarification_question = question
            return wf

        lower = objective.lower()
        matched_caps: list[str] = []
        for cap, keywords in _CAPABILITY_KEYWORDS:
            if any(kw in lower for kw in keywords) and cap not in matched_caps:
                matched_caps.append(cap)

        if not matched_caps:
            matched_caps = ["planning"]

        tasks: list[TaskSpec] = []
        prev_id: str | None = None
        for idx, cap in enumerate(matched_caps, 1):
            agent = self.select_agent(cap)
            task = TaskSpec(
                title=f"Step {idx}: {cap.replace('_', ' ').title()}",
                description=f"For objective ({objective!r}): perform {cap.replace('_', ' ')}.",
                required_capability=cap,
                assigned_agent_id=agent.id if agent else None,
                inputs={"objective": objective, "step": idx},
                expected_output=f"Concrete {cap.replace('_', ' ')} output",
                dependencies=[prev_id] if prev_id else [],
                status=TaskStatus.ASSIGNED if agent else TaskStatus.PENDING,
            )
            tasks.append(task)
            prev_id = task.id

        wf.tasks = tasks
        wf.status = WorkflowStatus.CREATED
        return wf
