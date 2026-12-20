import pytest
from conftest import FakeLLM, text_turn, tool_turn
from fastapi.testclient import TestClient

from jarvis.app import create_jarvis
from jarvis.config import ApprovalMode
from jarvis.server.app import RateLimiter, create_app


@pytest.fixture
def client(settings):
    j = create_jarvis(settings)
    with TestClient(create_app(settings, j)) as c:
        yield c


def test_health_status_tools(client):
    assert client.get("/healthz").json()["status"] == "ok"
    s = client.get("/api/status").json()
    assert s["mode"] == "offline" and s["tools"] >= 25 and "cpu_percent" in s["system"]
    tools = {t["name"]: t for t in client.get("/api/tools").json()}
    assert tools["run_command"]["risk"] == "danger"
    assert "<canvas" in client.get("/").text


def test_chat_rest(client):
    r = client.post("/api/chat", json={"message": "convert 3 kg to lb"}).json()
    assert r["text"] == "3 kg = 6.613868 lb." and r["tool_calls"][0]["name"] == "convert_units"
    assert client.post("/api/chat", json={"message": "  "}).status_code == 422
    assert (
        client.post("/api/chat", json={"message": "x", "session_id": "../etc"}).status_code == 422
    )
    run = client.get(f"/api/runs/{r['run_id']}").json()
    assert run["tool_calls"][0]["name"] == "convert_units"
    assert client.get("/api/runs/nope").status_code == 404
    assert client.get("/api/stats").json()["runs"] == 1
    assert (
        'jarvis_tool_calls_total{tool="convert_units",ok="true"} 1' in client.get("/metrics").text
    )


def test_memory_and_reminder_endpoints(client):
    created = client.post("/api/memory", json={"text": "User's cat is Miso"}).json()
    assert created["created"] is True
    assert (
        client.get("/api/memory", params={"q": "cat name"}).json()[0]["text"]
        == "User's cat is Miso"
    )
    assert client.delete(f"/api/memory/{created['id']}").json() == {"ok": True}
    assert client.delete(f"/api/memory/{created['id']}").status_code == 404
    client.post("/api/chat", json={"message": "remind me in 1 hour to stand up"})
    rem = client.get("/api/reminders").json()[0]
    assert rem["text"] == "stand up"
    assert client.delete(f"/api/reminders/{rem['id']}").json() == {"ok": True}


def test_auth_token(settings):
    settings.api_token = "s3cret"
    with TestClient(create_app(settings, create_jarvis(settings))) as c:
        assert c.get("/api/status").status_code == 401
        assert c.get("/api/status", headers={"Authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/api/status?token=s3cret").status_code == 200
        assert c.get("/healthz").status_code == 200
        with pytest.raises(Exception), c.websocket_connect("/ws?token=wrong") as ws:
            ws.receive_json()


def test_rate_limit(settings):
    settings.rate_limit_per_min = 2
    with TestClient(create_app(settings, create_jarvis(settings))) as c:
        codes = [
            c.post("/api/chat", json={"message": "what time is it"}).status_code for _ in range(3)
        ]
    assert codes == [200, 200, 429]
    assert RateLimiter(0).allow("x")


def test_websocket_chat_with_approval(settings):
    settings.approval_mode = ApprovalMode.ASK
    llm = FakeLLM(
        [tool_turn(("write_file", {"path": "hello.txt", "content": "hi"})), text_turn("Written.")]
    )
    j = create_jarvis(settings, llm=llm)
    with TestClient(create_app(settings, j)) as c, c.websocket_connect("/ws?session_id=w1") as ws:
        assert ws.receive_json()["data"]["mode"] == "online"
        ws.send_json({"type": "chat", "text": "save hi to hello.txt"})
        seen = []
        while True:
            msg = ws.receive_json()
            seen.append(msg["type"])
            if msg["type"] == "approval.requested":
                assert msg["data"]["tool"] == "write_file"
                ws.send_json({"type": "approve", "id": msg["data"]["id"], "approved": True})
            if msg["type"] == "run.finished":
                assert msg["data"]["text"] == "Written."
                break
    assert (settings.workspace_dir / "hello.txt").read_text() == "hi"
    assert (
        seen.index("approval.requested")
        < seen.index("approval.resolved")
        < seen.index("tool.finished")
    )


def test_rest_approval_endpoint(client):
    assert client.post("/api/approvals/nope", json={"approved": True}).status_code == 404
    assert client.get("/api/approvals").json() == []
