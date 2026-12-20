"""The HUD's first-run popup: save an API key to .env and go online without a restart."""

import os
import stat

import httpx
import pytest
from fastapi.testclient import TestClient

from jarvis.app import create_jarvis
from jarvis.brain import gemini
from jarvis.brain.gemini import GeminiLLM, verify_key
from jarvis.envfile import set_env_value
from jarvis.server.app import create_app

KEY = "AIzaSyTestKey_1234567890-abc"


@pytest.fixture
def client(settings):
    with TestClient(create_app(settings, create_jarvis(settings))) as c:
        yield c


def fake_verify(result):
    async def verify(key, model, client=None):
        if isinstance(result, Exception):
            raise result
        return result

    return verify


def test_status_and_hello_ask_for_a_key(client):
    s = client.get("/api/status").json()
    assert s["needs_key"] is True and s["key_name"] == "GOOGLE_API_KEY"
    with client.websocket_connect("/ws?session_id=abc") as ws:
        hello = ws.receive_json()
    assert hello["data"]["needs_key"] is True and hello["data"]["provider"] == "gemini"


def test_save_key_writes_env_and_goes_online(client, settings, monkeypatch):
    settings.env_path.write_text("# my settings\nJARVIS_CITY=Kolkata\nGOOGLE_API_KEY=\n")
    monkeypatch.setattr(gemini, "verify_key", fake_verify(None))
    r = client.post("/api/setup/key", json={"api_key": KEY})
    assert r.status_code == 200, r.text
    body = r.json()
    assert (
        body["mode"] == "online"
        and body["model"] == "gemini-3.5-flash-lite"
        and not body["warning"]
    )
    assert settings.env_path.read_text() == (
        f"# my settings\nJARVIS_CITY=Kolkata\nGOOGLE_API_KEY={KEY}\n"
    )
    assert stat.S_IMODE(os.stat(settings.env_path).st_mode) == 0o600
    s = client.get("/api/status").json()
    assert s["mode"] == "online" and s["needs_key"] is False
    assert KEY not in client.get("/api/status").text  # never echoed back


def test_rejected_key_is_not_saved(client, settings, monkeypatch):
    monkeypatch.setattr(gemini, "verify_key", fake_verify("Google rejected this API key"))
    r = client.post("/api/setup/key", json={"api_key": KEY})
    assert r.status_code == 400 and "rejected" in r.json()["detail"]
    assert not settings.env_path.exists()
    assert client.get("/api/status").json()["mode"] == "offline"


def test_no_network_saves_with_warning(client, settings, monkeypatch):
    monkeypatch.setattr(gemini, "verify_key", fake_verify(httpx.ConnectError("down")))
    r = client.post("/api/setup/key", json={"api_key": KEY}).json()
    assert r["mode"] == "online" and "couldn't reach Google" in r["warning"]
    assert f"GOOGLE_API_KEY={KEY}" in settings.env_path.read_text()


@pytest.mark.parametrize("bad", ["short", "has space in it 123", "line\nbreak123456", "x" * 301])
def test_bad_keys_are_refused(client, settings, bad):
    assert client.post("/api/setup/key", json={"api_key": bad}).status_code == 422
    assert not settings.env_path.exists()


def test_only_local_clients_may_set_the_key(settings, monkeypatch):
    monkeypatch.setattr(gemini, "verify_key", fake_verify(None))
    app = create_app(settings, create_jarvis(settings))
    with TestClient(app, client=("203.0.113.9", 5000)) as c:
        assert c.post("/api/setup/key", json={"api_key": KEY}).status_code == 403
    assert not settings.env_path.exists()


def test_set_env_value(tmp_path):
    p = tmp_path / ".env"
    set_env_value(p, "GOOGLE_API_KEY", "a1")
    assert p.read_text() == "GOOGLE_API_KEY=a1\n"
    p.write_text("A=1\nexport GOOGLE_API_KEY=old\nB=2\nGOOGLE_API_KEY=dup\n")
    set_env_value(p, "GOOGLE_API_KEY", "new")
    assert p.read_text() == "A=1\nGOOGLE_API_KEY=new\nB=2\n"
    with pytest.raises(ValueError):
        set_env_value(p, "GOOGLE_API_KEY", "a\nEVIL=1")
    with pytest.raises(ValueError):
        set_env_value(p, "bad name", "x")


@pytest.mark.parametrize(
    ("status", "expected"),
    [(200, None), (400, "rejected"), (403, "rejected"), (404, "not found"), (500, "HTTP 500")],
)
async def test_verify_key(status, expected):
    seen = {}

    def handler(request):
        seen["key"] = request.headers["x-goog-api-key"]
        seen["url"] = str(request.url)
        return httpx.Response(status)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as c:
        result = await verify_key("k123", "gemini-3.8-flash", client=c)
    assert seen["key"] == "k123" and seen["url"].endswith("/models/gemini-3.8-flash")
    assert (result is None) if expected is None else (expected in result)


def test_saved_key_builds_a_gemini_brain(client, monkeypatch):
    monkeypatch.setattr(gemini, "verify_key", fake_verify(None))
    client.post("/api/setup/key", json={"api_key": KEY})
    assert isinstance(client.app.state.jarvis.agent.llm, GeminiLLM)
