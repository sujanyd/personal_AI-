"""Command Centre API endpoints backed by real AgentRegistry & ApprovalGate state."""

from __future__ import annotations

from typing import Any

import psutil
from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel

router = APIRouter(prefix="/api/cc", tags=["command-centre"])


class CreateAgentBody(BaseModel):
    name: str
    role: str
    capabilities: list[str] = []
    tools: list[str] = []
    temporary: bool = False


@router.get("/agents")
async def list_agents(request: Request) -> list[dict[str, Any]]:
    jarvis = request.app.state.jarvis
    return [a.model_dump(mode="json") for a in jarvis.agents.list()]


@router.post("/agents")
async def create_agent(body: CreateAgentBody, request: Request) -> dict[str, Any]:
    jarvis = request.app.state.jarvis
    agent = jarvis.agents.create_dynamic(
        name=body.name,
        role=body.role,
        capabilities=body.capabilities,
        tools=body.tools,
        temporary=body.temporary,
    )
    return agent.model_dump(mode="json")


@router.post("/agents/{agent_id}/activate")
async def activate_agent(agent_id: str, request: Request) -> dict[str, Any]:
    jarvis = request.app.state.jarvis
    try:
        return jarvis.agents.activate(agent_id).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Agent not found") from exc


@router.post("/agents/{agent_id}/deactivate")
async def deactivate_agent(agent_id: str, request: Request) -> dict[str, Any]:
    jarvis = request.app.state.jarvis
    try:
        return jarvis.agents.deactivate(agent_id).model_dump(mode="json")
    except KeyError as exc:
        raise HTTPException(status_code=404, detail="Agent not found") from exc


@router.get("/resources")
async def system_resources() -> dict[str, Any]:
    mem = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    return {
        "cpu_percent": psutil.cpu_percent(interval=None),
        "memory_percent": mem.percent,
        "disk_percent": disk.percent,
    }


@router.get("/summary")
async def summary(request: Request) -> dict[str, Any]:
    jarvis = request.app.state.jarvis
    return {
        "mode": jarvis.agent.mode,
        "provider": jarvis.settings.provider,
        "model": jarvis.settings.model,
        "fallback_models": jarvis.settings.fallback_models,
        "approval_mode": jarvis.settings.approval_mode.value,
        "tools_count": len(jarvis.registry),
        "agents_count": len(jarvis.agents.list()),
        "active_agents_count": len(jarvis.agents.list(active_only=True)),
        "facts_count": len(jarvis.memory.list_facts(limit=500)),
        "reminders_count": len(jarvis.memory.pending_reminders()),
    }


@router.get("/memory")
async def list_memory(request: Request) -> list[dict[str, Any]]:
    jarvis = request.app.state.jarvis
    facts = jarvis.memory.list_facts(limit=100)
    return [{"key": f.key, "value": f.value, "category": f.category} for f in facts]


@router.get("/reminders")
async def list_reminders(request: Request) -> list[dict[str, Any]]:
    jarvis = request.app.state.jarvis
    return jarvis.memory.pending_reminders()


@router.get("/tools")
async def list_tools(request: Request) -> list[dict[str, Any]]:
    jarvis = request.app.state.jarvis
    return jarvis.registry.describe()


@router.get("/config")
async def get_config(request: Request) -> dict[str, Any]:
    s = request.app.state.jarvis.settings
    return {
        "provider": s.provider,
        "model": s.model,
        "fallback_models": s.fallback_models,
        "effort": s.effort,
        "max_tokens": s.max_tokens,
        "approval_mode": s.approval_mode.value,
        "approval_timeout_s": s.approval_timeout_s,
        "rate_limit_per_min": s.rate_limit_per_min,
        "shell_allowlist": s.shell_allowlist,
    }
