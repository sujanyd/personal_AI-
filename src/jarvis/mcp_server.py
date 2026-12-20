"""Expose Jarvis' tools to other AI apps (Claude Desktop, Claude Code, …) over MCP.

Only SAFE-tier tools are exported by default; set ``JARVIS_MCP_ALLOW_RISKY=1`` to export the
rest, flagged with MCP's ``destructiveHint`` so the client asks its user before each call.
Memory and reminders are shared with the HUD, so "remember X" in Claude Desktop shows up in
Jarvis too.
"""

from __future__ import annotations

import inspect
import os
from typing import Annotated, Any

from pydantic import Field

from jarvis.app import create_jarvis
from jarvis.tools.base import Risk, Tool, ToolContext


def _make_handler(t: Tool, ctx: ToolContext) -> Any:
    async def handler(**kwargs: Any) -> str:
        result = await t.run(kwargs, ctx)
        return result.content if result.ok else f"ERROR: {result.content}"

    params = [
        inspect.Parameter(
            name,
            inspect.Parameter.KEYWORD_ONLY,
            annotation=Annotated[field.annotation, Field(description=field.description)],
            default=inspect.Parameter.empty if field.is_required() else field.default,
        )
        for name, field in t.args_model.model_fields.items()
    ]
    handler.__signature__ = inspect.Signature(params, return_annotation=str)  # type: ignore[attr-defined]
    handler.__name__ = t.name
    handler.__doc__ = t.description
    return handler


def build_server() -> Any:
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations

    j = create_jarvis()
    allow_risky = os.environ.get("JARVIS_MCP_ALLOW_RISKY") == "1"
    server = MCPServer(
        name="jarvis",
        instructions="Personal assistant tools: memory, reminders, "
        "files, system status, web and utilities.",
    )
    ctx = ToolContext(j.settings, j.memory, j.bus, j.scheduler, "mcp", None)
    for t in j.registry.all():
        if t.risk > Risk.SAFE and not allow_risky:
            continue
        server.add_tool(
            _make_handler(t, ctx),
            name=t.name,
            description=t.description,
            annotations=ToolAnnotations(
                read_only_hint=t.risk == Risk.SAFE, destructive_hint=t.risk == Risk.DANGER
            ),
        )
    return server


def serve_stdio() -> None:  # pragma: no cover - exercised manually with an MCP client
    build_server().run("stdio")
