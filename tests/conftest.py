from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import pytest

from jarvis.approvals import ApprovalGate
from jarvis.brain.agent import Agent
from jarvis.brain.llm import Turn
from jarvis.config import ApprovalMode, Settings
from jarvis.events import EventBus
from jarvis.memory.store import MemoryStore
from jarvis.tools.base import ToolContext, build_registry


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        anthropic_api_key=None,
        google_api_key=None,
        env_path=tmp_path / ".env",
        data_dir=tmp_path / "data",
        workspace_dir=tmp_path / "ws",
        plugins_dir=tmp_path / "plugins",
        approval_mode=ApprovalMode.AUTO,
        approval_timeout_s=2,
        rate_limit_per_min=0,
    )
    s.ensure_dirs()
    return s


@pytest.fixture
def memory() -> MemoryStore:
    store = MemoryStore(":memory:")
    yield store
    store.close()


@pytest.fixture
def bus() -> EventBus:
    return EventBus()


@pytest.fixture
def ctx(settings: Settings, memory: MemoryStore, bus: EventBus) -> ToolContext:
    return ToolContext(settings, memory, bus, None, "test")


@pytest.fixture(scope="session")
def registry():
    return build_registry(None)


def tool_turn(*calls: tuple[str, dict[str, Any]], text: str = "") -> Turn:
    content: list[dict[str, Any]] = []
    if text:
        content.append({"type": "text", "text": text})
    tool_calls = []
    for i, (name, args) in enumerate(calls):
        call_id = f"toolu_{name}_{i}"
        content.append({"type": "tool_use", "id": call_id, "name": name, "input": args})
        tool_calls.append((call_id, name, args))
    return Turn(content, "tool_use", 100, 20, tool_calls, text)


def text_turn(text: str, stop: str = "end_turn") -> Turn:
    return Turn([{"type": "text", "text": text}], stop, 120, 30, [], text)


class FakeLLM:
    """Scripted stand-in for Claude. Each entry is a Turn or a callable(messages) -> Turn."""

    name = "fake"

    def __init__(
        self,
        script: list[Turn | Callable[[list[dict[str, Any]]], Turn] | Exception],
        json_script: list[dict[str, Any]] | None = None,
    ) -> None:
        self.script = list(script)
        self.json_script = list(json_script or [])
        self.calls: list[list[dict[str, Any]]] = []
        self.systems: list[str] = []
        self.tools_seen: list[list[dict[str, Any]]] = []

    async def turn(self, system, messages, tools, on_text=None, on_thinking=None) -> Turn:
        self.calls.append([dict(m) for m in messages])
        self.systems.append(system)
        self.tools_seen.append(tools)
        if not self.script:
            raise AssertionError("FakeLLM ran out of script")
        step = self.script.pop(0)
        if isinstance(step, Exception):
            raise step
        turn = step(messages) if callable(step) else step
        if on_thinking:
            on_thinking("considering…")
        if on_text and turn.text:
            on_text(turn.text)
        return turn

    async def complete_json(self, system, prompt, schema) -> dict[str, Any]:
        self.calls.append([{"role": "user", "content": prompt}])
        return self.json_script.pop(0)


@pytest.fixture
def make_agent(settings: Settings, memory: MemoryStore, bus: EventBus, registry):
    def _make(llm=None, mode: ApprovalMode = ApprovalMode.AUTO, timeout: float = 2.0) -> Agent:
        gate = ApprovalGate(bus, mode, timeout)
        return Agent(settings, registry, memory, bus, gate, llm)

    return _make
