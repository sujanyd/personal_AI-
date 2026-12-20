"""Load test against a running Jarvis server.

    JARVIS_RATE_LIMIT_PER_MIN=0 jarvis serve &
    python bench/load_test.py --requests 2000 --concurrency 50 --ws-clients 50

REST: mixed offline-brain traffic (maths, time, conversions, memory recall, reminders listing).
WebSocket: N clients connected at once, each sending chats and waiting for run.finished.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
import statistics
import time

import httpx

PROMPTS = [
    "what's 17 times 23",
    "what time is it",
    "convert 12 km to miles",
    "what's 15% of 820",
    "what's my favourite band",
    "list my reminders",
    "100 f in c",
    "square root of 1764",
]


def pct(values: list[float], p: float) -> float:
    values = sorted(values)
    return round(values[min(len(values) - 1, int(p * len(values)))], 1)


async def rest(base: str, total: int, concurrency: int) -> dict:
    latencies: list[float] = []
    errors = 0
    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(base_url=base, timeout=30) as client:
        await client.post("/api/memory", json={"text": "User's favourite band is Coldplay"})

        async def one(i: int) -> None:
            nonlocal errors
            async with sem:
                start = time.perf_counter()
                r = await client.post(
                    "/api/chat",
                    json={
                        "message": random.choice(PROMPTS),
                        "session_id": f"load-{i % concurrency}",
                    },
                )
                latencies.append((time.perf_counter() - start) * 1000)
                if r.status_code != 200 or r.json().get("error"):
                    errors += 1

        start = time.perf_counter()
        await asyncio.gather(*(one(i) for i in range(total)))
        wall = time.perf_counter() - start
    return {
        "requests": total,
        "concurrency": concurrency,
        "errors": errors,
        "throughput_rps": round(total / wall, 1),
        "p50_ms": pct(latencies, 0.5),
        "p95_ms": pct(latencies, 0.95),
        "p99_ms": pct(latencies, 0.99),
        "mean_ms": round(statistics.mean(latencies), 1),
    }


async def websockets(base: str, clients: int, messages: int) -> dict:
    import websockets as ws_lib  # installed with uvicorn[standard]

    url = base.replace("http", "ws") + "/ws"
    latencies: list[float] = []
    failures = 0

    async def client(i: int) -> None:
        nonlocal failures
        try:
            async with ws_lib.connect(f"{url}?session_id=ws-{i}") as sock:
                await sock.recv()  # hello
                for _ in range(messages):
                    start = time.perf_counter()
                    await sock.send(json.dumps({"type": "chat", "text": random.choice(PROMPTS)}))
                    while json.loads(await sock.recv())["type"] != "run.finished":
                        pass
                    latencies.append((time.perf_counter() - start) * 1000)
        except Exception:
            failures += 1

    start = time.perf_counter()
    await asyncio.gather(*(client(i) for i in range(clients)))
    wall = time.perf_counter() - start
    return {
        "clients": clients,
        "messages_each": messages,
        "failed_clients": failures,
        "throughput_rps": round(len(latencies) / wall, 1),
        "p50_ms": pct(latencies, 0.5),
        "p95_ms": pct(latencies, 0.95),
        "p99_ms": pct(latencies, 0.99),
    }


async def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8765")
    ap.add_argument("--requests", type=int, default=2000)
    ap.add_argument("--concurrency", type=int, default=50)
    ap.add_argument("--ws-clients", type=int, default=50)
    ap.add_argument("--ws-messages", type=int, default=10)
    args = ap.parse_args()
    report = {
        "rest": await rest(args.base, args.requests, args.concurrency),
        "websocket": await websockets(args.base, args.ws_clients, args.ws_messages),
    }
    async with httpx.AsyncClient(base_url=args.base) as c:
        report["server_stats"] = (await c.get("/api/stats")).json()["latency_ms"]
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    asyncio.run(main())
