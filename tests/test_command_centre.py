"""Tests for the Multi-Agent Command Centre API and static assets."""

from __future__ import annotations

from fastapi.testclient import TestClient

from jarvis.app import create_jarvis
from jarvis.config import Settings
from jarvis.server.app import create_app
from jarvis.server.command_centre import router as cc_router


def test_command_centre_api_and_static_ui(tmp_path):
    settings = Settings(data_dir=tmp_path / "data", env_path=tmp_path / ".env", force_offline=True)
    jarvis = create_jarvis(settings)
    app = create_app(settings, jarvis)
    app.include_router(cc_router)

    with TestClient(app) as client:
        # List built-in agents
        res = client.get("/api/cc/agents")
        assert res.status_code == 200
        assert len(res.json()) == 8

        # Create dynamic agent
        created = client.post(
            "/api/cc/agents",
            json={"name": "CustomOps", "role": "Ops Helper"},
        )
        assert created.status_code == 200
        agent_id = created.json()["id"]

        # Deactivate and activate
        deact = client.post(f"/api/cc/agents/{agent_id}/deactivate")
        assert deact.status_code == 200
        assert deact.json()["active"] is False

        act = client.post(f"/api/cc/agents/{agent_id}/activate")
        assert act.status_code == 200
        assert act.json()["active"] is True

        # System resources
        r = client.get("/api/cc/resources")
        assert r.status_code == 200
        assert "cpu_percent" in r.json()

        # Command Centre JS is served
        js = client.get("/static/command_centre.js")
        assert js.status_code == 200
        assert "Agent Registry" in js.text

        # Summary, memory, reminders, tools, config
        assert client.get("/api/cc/summary").status_code == 200
        assert client.get("/api/cc/memory").status_code == 200
        assert client.get("/api/cc/reminders").status_code == 200
        assert len(client.get("/api/cc/tools").json()) >= 20
        assert client.get("/api/cc/config").json()["provider"] in {"gemini", "claude"}
