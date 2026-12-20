"""The tool system: a decorator that turns a typed async function into an LLM tool.

    class WeatherArgs(BaseModel):
        city: str = Field(description="City name")

    @tool("weather", "Current weather for a city", risk=Risk.SAFE)
    async def weather(args: WeatherArgs, ctx: ToolContext) -> ToolResult: ...

The argument model is the single source of truth: it produces the JSON schema sent to Claude,
validates whatever the model (or the offline router, or an MCP client) passes in, and gives
type-checked access inside the function.
"""

from __future__ import annotations

import asyncio
import importlib.util
import inspect
import logging
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any

import httpx
from pydantic import BaseModel, ValidationError

if TYPE_CHECKING:  # pragma: no cover
    from jarvis.config import Settings
    from jarvis.events import EventBus
    from jarvis.memory.store import MemoryStore
    from jarvis.scheduler import Scheduler

log = logging.getLogger(__name__)


class Risk(IntEnum):
    """Permission tier. The approval gate decides per tier what needs a human."""

    SAFE = 0  # read-only, local, reversible (clock, maths, memory recall)
    CONFIRM = 1  # side effects the user would want to know about (write a file, open an app)
    DANGER = 2  # can destroy data or run arbitrary code (shell, delete, run code)


@dataclass(slots=True)
class ToolResult:
    ok: bool
    content: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def success(cls, content: str, **data: Any) -> ToolResult:
        return cls(ok=True, content=content, data=data)

    @classmethod
    def error(cls, content: str, **data: Any) -> ToolResult:
        return cls(ok=False, content=content, data=data)


@dataclass(slots=True)
class ToolContext:
    """Everything a tool may touch. Passed explicitly, so tests can swap any part."""

    settings: Settings
    memory: MemoryStore
    bus: EventBus
    scheduler: Scheduler | None = None
    session_id: str = "default"
    llm: Any = None  # brain.llm.LLM when online; lets tools such as the dev agent think


ToolFn = Callable[[Any, ToolContext], Awaitable[ToolResult]]


@dataclass(slots=True)
class Tool:
    name: str
    description: str
    args_model: type[BaseModel]
    fn: ToolFn
    risk: Risk = Risk.SAFE
    tags: tuple[str, ...] = ()
    timeout_s: float | None = None

    def schema(self) -> dict[str, Any]:
        schema = self.args_model.model_json_schema()
        schema.pop("title", None)
        schema.setdefault("properties", {})
        schema["additionalProperties"] = False
        return schema

    def to_anthropic(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": f"{self.description} [risk: {self.risk.name.lower()}]",
            "input_schema": self.schema(),
            "eager_input_streaming": True,
        }

    def validate(self, raw: dict[str, Any] | None) -> BaseModel:
        return self.args_model.model_validate(raw or {})

    async def run(
        self, raw: dict[str, Any] | None, ctx: ToolContext, default_timeout: float = 30.0
    ) -> ToolResult:
        """Validate, execute with a timeout, and convert every failure into a ToolResult."""
        if raw and "__invalid_json__" in raw:
            return ToolResult.error(f"Arguments for {self.name} were not valid JSON; try again")
        try:
            args = self.validate(raw)
        except ValidationError as exc:
            problems = "; ".join(
                f"{'.'.join(str(p) for p in e['loc']) or 'input'}: {e['msg']}" for e in exc.errors()
            )
            return ToolResult.error(f"Invalid arguments for {self.name}: {problems}")
        try:
            return await asyncio.wait_for(self.fn(args, ctx), self.timeout_s or default_timeout)
        except TimeoutError:
            return ToolResult.error(f"{self.name} timed out")
        except httpx.HTTPError as exc:
            return ToolResult.error(f"{self.name}: network problem ({type(exc).__name__})")
        except Exception as exc:  # a broken tool must never take the assistant down
            log.exception("tool %s crashed", self.name)
            return ToolResult.error(f"{self.name} failed: {type(exc).__name__}: {exc}")


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, t: Tool) -> Tool:
        if t.name in self._tools:
            raise ValueError(f"duplicate tool name: {t.name}")
        self._tools[t.name] = t
        return t

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def __contains__(self, name: object) -> bool:
        return name in self._tools

    def __len__(self) -> int:
        return len(self._tools)

    def all(self) -> list[Tool]:
        return sorted(self._tools.values(), key=lambda t: t.name)

    def anthropic_schemas(self) -> list[dict[str, Any]]:
        return [t.to_anthropic() for t in self.all()]

    def describe(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "risk": t.risk.name.lower(),
                "tags": list(t.tags),
                "schema": t.schema(),
            }
            for t in self.all()
        ]


# Tools declared with @tool land here; build_registry() copies them into a fresh registry.
_DECLARED: list[Tool] = []


def tool(
    name: str,
    description: str,
    *,
    risk: Risk = Risk.SAFE,
    tags: tuple[str, ...] = (),
    timeout_s: float | None = None,
) -> Callable[[ToolFn], ToolFn]:
    def decorator(fn: ToolFn) -> ToolFn:
        params = list(inspect.signature(fn).parameters.values())
        if len(params) != 2:
            raise TypeError(f"tool {name} must take (args, ctx)")
        hints = inspect.get_annotations(fn, eval_str=True)
        args_model = hints.get(params[0].name)
        if not (isinstance(args_model, type) and issubclass(args_model, BaseModel)):
            raise TypeError(f"tool {name}: first parameter must be annotated with a pydantic model")
        if not inspect.iscoroutinefunction(fn):
            raise TypeError(f"tool {name} must be async")
        _DECLARED.append(Tool(name, description, args_model, fn, risk, tags, timeout_s))
        return fn

    return decorator


def load_plugins(directory: Path) -> list[str]:
    """Import every ``*.py`` in the plugins folder so their @tool declarations register."""
    loaded: list[str] = []
    if not directory.is_dir():
        return loaded
    for path in sorted(directory.glob("*.py")):
        if path.name.startswith("_"):
            continue
        spec = importlib.util.spec_from_file_location(f"jarvis_plugin_{path.stem}", path)
        if spec is None or spec.loader is None:
            continue
        module = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(module)
            loaded.append(path.stem)
        except Exception:
            log.exception("plugin %s failed to load", path.name)
    return loaded


def build_registry(plugins_dir: Path | None = None) -> ToolRegistry:
    # Importing the built-in modules runs their @tool decorators exactly once.
    from jarvis.tools import (  # noqa: F401
        code,
        files,
        memory_tools,
        reminders,
        shell,
        system,
        utility,
        web,
    )

    if plugins_dir is not None:
        load_plugins(plugins_dir)
    registry = ToolRegistry()
    seen: set[str] = set()
    for t in _DECLARED:
        if t.name in seen:  # re-imported plugin; first declaration wins
            continue
        seen.add(t.name)
        registry.register(t)
    return registry


def timed() -> Callable[[], float]:
    start = time.perf_counter()
    return lambda: round((time.perf_counter() - start) * 1000, 1)
