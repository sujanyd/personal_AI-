"""Built-in permanent specialized agent definitions for J.A.R.V.I.S."""

from __future__ import annotations

from jarvis.agents.models import (
    AgentConfig,
    AgentKind,
    AgentStatus,
    MemoryAccess,
    PermissionBoundary,
)
from jarvis.agents.registry import AgentRegistry
from jarvis.config import ApprovalMode

BUILTIN_AGENTS: list[AgentConfig] = [
    AgentConfig(
        id="builtin-researcher",
        name="Researcher",
        role="Information Gathering & Synthesis Specialist",
        responsibilities=[
            "Search the web and fetch reference pages",
            "Synthesize findings with citations",
            "Recall prior research from shared memory",
        ],
        capabilities=["web_search", "research", "summarization", "fact_checking"],
        kind=AgentKind.PERMANENT,
        tools=["web_search", "fetch_page", "recall", "remember", "search_conversations"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=True, private_namespace="agent:researcher"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.AUTO,
            allowed_tools=[
                "web_search",
                "fetch_page",
                "recall",
                "remember",
                "search_conversations",
            ],
            max_risk="safe",
            allow_network=True,
            allow_shell=False,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-developer",
        name="Developer",
        role="Software Engineering & Implementation Specialist",
        responsibilities=[
            "Write, edit, and refactor source code",
            "Run build and test commands",
            "Debug runtime and type errors",
        ],
        capabilities=["coding", "debugging", "refactoring", "python"],
        kind=AgentKind.PERMANENT,
        tools=["read_file", "write_file", "edit_file", "list_dir", "run_shell", "run_python"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=True, private_namespace="agent:developer"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.ASK,
            max_risk="confirm",
            allow_network=False,
            allow_shell=True,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-code-reviewer",
        name="Code Reviewer",
        role="Code Quality, Security & Architecture Reviewer",
        responsibilities=[
            "Inspect diffs and source files for bugs and security issues",
            "Verify adherence to project conventions",
            "Recommend targeted improvements",
        ],
        capabilities=["code_review", "security_audit", "static_analysis"],
        kind=AgentKind.PERMANENT,
        tools=["read_file", "list_dir", "recall", "search_conversations"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=False, private_namespace="agent:code_reviewer"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.AUTO,
            allowed_tools=["read_file", "list_dir", "recall", "search_conversations"],
            max_risk="safe",
            allow_network=False,
            allow_shell=False,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-analyst",
        name="Analyst",
        role="Data, Metrics & Decision Analysis Specialist",
        responsibilities=[
            "Analyze structured data, logs, and benchmarks",
            "Perform calculations and unit conversions",
            "Produce clear comparative summaries",
        ],
        capabilities=["data_analysis", "math", "benchmarking", "reporting"],
        kind=AgentKind.PERMANENT,
        tools=["read_file", "run_python", "calculate", "convert_units", "recall"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=True, private_namespace="agent:analyst"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.ASK,
            max_risk="confirm",
            allow_network=False,
            allow_shell=False,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-planner",
        name="Planner",
        role="Goal Decomposition & Workflow Orchestrator",
        responsibilities=[
            "Break complex user goals into ordered tasks",
            "Assign tasks to specialized agents",
            "Schedule reminders and recurring routines",
        ],
        capabilities=["planning", "task_decomposition", "scheduling", "orchestration"],
        kind=AgentKind.PERMANENT,
        tools=["recall", "remember", "add_reminder", "list_reminders", "search_conversations"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=True, private_namespace="agent:planner"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.AUTO,
            max_risk="safe",
            allow_network=False,
            allow_shell=False,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-browser-operator",
        name="Browser Operator",
        role="Web Navigation & Page Interaction Specialist",
        responsibilities=[
            "Open URLs and inspect web page contents",
            "Extract structured information from web pages",
        ],
        capabilities=["web_browsing", "page_extraction", "ui_automation"],
        kind=AgentKind.PERMANENT,
        tools=["fetch_page", "web_search", "open_url"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=False, private_namespace="agent:browser_operator"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.ASK,
            max_risk="confirm",
            allow_network=True,
            allow_shell=False,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-file-manager",
        name="File Manager",
        role="Filesystem Organization & Document Specialist",
        responsibilities=[
            "Inspect directories and organize workspace files",
            "Read, create, and update documents safely",
        ],
        capabilities=["file_management", "filesystem", "organization"],
        kind=AgentKind.PERMANENT,
        tools=["read_file", "write_file", "edit_file", "list_dir"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=False, private_namespace="agent:file_manager"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.ASK,
            max_risk="confirm",
            allow_network=False,
            allow_shell=False,
        ),
        status=AgentStatus.IDLE,
    ),
    AgentConfig(
        id="builtin-tester",
        name="Tester",
        role="Verification, QA & Test Execution Specialist",
        responsibilities=[
            "Run test suites, linters, and type checks",
            "Verify bug fixes and report regressions",
        ],
        capabilities=["testing", "qa", "verification", "linting"],
        kind=AgentKind.PERMANENT,
        tools=["read_file", "list_dir", "run_shell", "run_python"],
        memory_access=MemoryAccess(
            shared_read=True, shared_write=True, private_namespace="agent:tester"
        ),
        permissions=PermissionBoundary(
            approval_mode=ApprovalMode.ASK,
            max_risk="confirm",
            allow_network=False,
            allow_shell=True,
        ),
        status=AgentStatus.IDLE,
    ),
]


def seed_builtin_agents(registry: AgentRegistry) -> int:
    """Idempotently register all built-in agents if not already present."""
    added = 0
    for agent in BUILTIN_AGENTS:
        if registry.get(agent.id) is None and registry.get_by_name(agent.name) is None:
            registry.register(agent)
            added += 1
    return added
