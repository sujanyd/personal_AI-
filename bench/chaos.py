"""Chaos test: abuse a real server process, kill -9 it mid-traffic, restart, verify integrity.

    python bench/chaos.py            # starts and kills its own server on a free port

Pass criteria: zero 5xx responses, zero unhandled tracebacks in the server log, the server
survives every abusive client, and after a hard kill all facts/reminders survive, the SQLite
file passes integrity_check, and in-flight runs are marked "interrupted".
"""

from __future__ import annotations

import asyncio
import json
import os
import random
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import httpx
import websockets

random.seed(7)


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def start(data: Path, port: int, log: Path) -> subprocess.Popen:
    env = {
        **os.environ,
        "JARVIS_DATA_DIR": str(data),
        "JARVIS_WORKSPACE_DIR": str(data / "ws"),
        "JARVIS_PLUGINS_DIR": str(data / "none"),
        "JARVIS_RATE_LIMIT_PER_MIN": "0",
        "JARVIS_APPROVAL_MODE": "ask",
        "JARVIS_APPROVAL_TIMEOUT_S": "2",
    }
    env.pop("ANTHROPIC_API_KEY", None)
    proc = subprocess.Popen(
        [sys.executable, "-m", "jarvis.cli", "serve", "--port", str(port)],
        env=env,
        stdout=log.open("a"),
        stderr=subprocess.STDOUT,
    )
    for _ in range(100):
        try:
            if httpx.get(f"http://127.0.0.1:{port}/healthz", timeout=0.5).status_code == 200:
                return proc
        except httpx.HTTPError:
            time.sleep(0.1)
    raise RuntimeError("server did not start")


def junk() -> bytes:
    choices = [
        lambda: os.urandom(random.randint(1, 3000)),
        lambda: json.dumps({"message": random.choice([None, 1, [], {}, "x" * 9000])}).encode(),
        lambda: json.dumps(
            {"message": "hi", "images": [{"media_type": "image/png", "data": "!!!"}]}
        ).encode(),
        lambda: b'{"message": "' + "\\ud800".encode() + b'"}',
        lambda: json.dumps({"message": "hi", "session_id": "../../etc"}).encode(),
        lambda: b"{" * 5000,
        lambda: json.dumps({"message": "\x00\x01\x02 null bytes"}).encode(),
        lambda: json.dumps({"message": "remind me in 9999999999 days to x"}).encode(),
        lambda: json.dumps({"message": "what's " + "9" * 400 + " times " + "9" * 400}).encode(),
        lambda: json.dumps({"message": "read file ../../../../etc/passwd"}).encode(),
        lambda: json.dumps({"message": "write a note: " + "🙂" * 2000}).encode(),
    ]
    return random.choice(choices)()


async def abuse_rest(base: str, n: int) -> dict:
    codes: dict[int, int] = {}
    async with httpx.AsyncClient(base_url=base, timeout=30) as c:

        async def one():
            path = random.choice(["/api/chat", "/api/memory", "/api/approvals/x", "/api/runs/zz"])
            method = random.choice(["POST", "POST", "GET", "DELETE", "PUT"])
            try:
                r = await c.request(
                    method, path, content=junk(), headers={"content-type": "application/json"}
                )
                codes[r.status_code] = codes.get(r.status_code, 0) + 1
            except httpx.HTTPError as exc:
                codes[-1] = codes.get(-1, 0) + 1
                print("transport error", type(exc).__name__)

        await asyncio.gather(*(one() for _ in range(n)))
    return codes


async def abuse_ws(url: str, clients: int) -> dict:
    stats = {"errors_sent_back": 0, "abrupt_disconnects": 0}

    async def one(i: int):
        try:
            async with websockets.connect(f"{url}?session_id=chaos{i}", max_size=None) as ws:
                await ws.recv()
                for _ in range(10):
                    frame = random.choice(
                        [
                            "nonsense",
                            "[]",
                            '{"type":"chat"}',
                            '{"type":"approve","id":1}',
                            json.dumps({"type": "chat", "text": "write a note: chaos " + str(i)}),
                            json.dumps({"type": "chat", "text": "what's 2+2"}),
                            "x" * 100_000,
                        ]
                    )
                    await ws.send(frame)
                if i % 3 == 0:
                    stats["abrupt_disconnects"] += 1
                    ws.transport.abort() if hasattr(ws, "transport") else None
                    return
                deadline = time.time() + 3
                while time.time() < deadline:
                    try:
                        msg = json.loads(await asyncio.wait_for(ws.recv(), 0.5))
                    except (asyncio.TimeoutError, TimeoutError):
                        continue
                    stats["errors_sent_back"] += msg["type"] == "error"
        except websockets.ConnectionClosed:
            stats["abrupt_disconnects"] += 0

    await asyncio.gather(*(one(i) for i in range(clients)))
    return stats


async def background_traffic(base: str, stop: asyncio.Event) -> int:
    sent = 0
    async with httpx.AsyncClient(base_url=base, timeout=5) as c:
        while not stop.is_set():
            try:
                await c.post(
                    "/api/chat",
                    json={"message": f"remember that chaos fact {sent} is value {sent * 31}"},
                )
                sent += 1
            except httpx.HTTPError:
                return sent


def main() -> int:
    tmp = Path(tempfile.mkdtemp(prefix="jarvis-chaos-"))
    log = tmp / "server.log"
    port = free_port()
    base, ws_url = f"http://127.0.0.1:{port}", f"ws://127.0.0.1:{port}/ws"
    report: dict = {}

    proc = start(tmp, port, log)
    httpx.post(f"{base}/api/memory", json={"text": "User's safe word is pineapple"})
    httpx.post(f"{base}/api/chat", json={"message": "remind me tomorrow at 9am to survive chaos"})

    report["rest_abuse_status_codes"] = asyncio.run(abuse_rest(base, 1500))
    report["ws_abuse"] = asyncio.run(abuse_ws(ws_url, 60))
    report["alive_after_abuse"] = httpx.get(f"{base}/healthz").status_code == 200

    async def kill_mid_traffic():
        stop = asyncio.Event()
        task = asyncio.create_task(background_traffic(base, stop))
        await asyncio.sleep(1.5)
        proc.send_signal(signal.SIGKILL)
        await asyncio.sleep(0.3)
        stop.set()
        return await task

    report["writes_before_kill"] = asyncio.run(kill_mid_traffic())
    proc.wait()

    db = sqlite3.connect(tmp / "jarvis.db")
    report["integrity_check"] = db.execute("PRAGMA integrity_check").fetchone()[0]
    db.close()

    proc = start(tmp, port, log)
    facts = httpx.get(f"{base}/api/memory", params={"q": "safe word"}).json()
    report["fact_survived"] = bool(facts) and "pineapple" in facts[0]["text"]
    report["reminder_survived"] = any(
        "survive chaos" in r["text"] for r in httpx.get(f"{base}/api/reminders").json()
    )
    runs = httpx.get(f"{base}/api/runs", params={"limit": 500}).json()
    report["runs_left_running"] = sum(r["status"] == "running" for r in runs)
    report["chaos_facts_persisted"] = httpx.get(f"{base}/api/status").json()["facts"]
    report["works_after_restart"] = (
        "4" in httpx.post(f"{base}/api/chat", json={"message": "what's 2+2"}).json()["text"]
    )
    proc.terminate()
    proc.wait()

    text = log.read_text()
    report["tracebacks_in_log"] = text.count("Traceback")
    report["status_5xx"] = sum(
        v for k, v in report["rest_abuse_status_codes"].items() if isinstance(k, int) and k >= 500
    )
    print(json.dumps(report, indent=2, default=str))
    ok = (
        report["status_5xx"] == 0
        and report["tracebacks_in_log"] == 0
        and report["alive_after_abuse"]
        and report["integrity_check"] == "ok"
        and report["fact_survived"]
        and report["reminder_survived"]
        and report["runs_left_running"] == 0
        and report["works_after_restart"]
    )
    print("CHAOS TEST", "PASSED" if ok else "FAILED", f"(log: {log})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
