"""HTTP + WebSocket API and the HUD.

* ``/ws`` streams every event of a session (tokens, tool calls, approvals, reminders) and
  accepts chat messages and approval decisions, so the HUD feels live.
* ``/api/*`` is a plain REST surface for scripts, tests and the load test.
* ``/metrics`` exposes Prometheus counters.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import secrets
import time
from collections import defaultdict, deque
from collections.abc import AsyncIterator
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from jarvis import __version__
from jarvis.app import Jarvis, create_jarvis
from jarvis.brain import gemini
from jarvis.brain.llm import make_llm
from jarvis.config import Settings, get_settings
from jarvis.envfile import set_env_value
from jarvis.events import Event
from jarvis.tools.system import snapshot

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
MAX_IMAGE_B64 = 7_000_000  # ~5 MB image
MAX_BODY_BYTES = 25_000_000  # 3 images + text, with JSON overhead
SESSION_RE = re.compile(r"[\w-]{1,64}")


class ImageIn(BaseModel):
    media_type: str = Field(pattern=r"^image/(png|jpeg|webp|gif)$")
    data: str = Field(max_length=MAX_IMAGE_B64, pattern=r"^[A-Za-z0-9+/=]+$")


class ChatIn(BaseModel):
    message: str = Field("", max_length=8000)
    session_id: str = Field("default", pattern=r"^[\w-]{1,64}$")
    images: list[ImageIn] = Field(default_factory=list, max_length=3)


class FactIn(BaseModel):
    text: str = Field(min_length=3, max_length=500)
    category: str = "general"


class ApiKeyIn(BaseModel):
    api_key: str = Field(min_length=10, max_length=300, pattern=r"^[A-Za-z0-9_\-.]+$")


LOCAL_HOSTS = {"127.0.0.1", "::1", "localhost", "testclient"}


class ApprovalIn(BaseModel):
    approved: bool
    always: bool = False


class RateLimiter:
    """Sliding-window limiter per client key."""

    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self.hits: dict[str, deque[float]] = defaultdict(deque)

    def allow(self, key: str) -> bool:
        if self.per_minute <= 0:
            return True
        now = time.monotonic()
        window = self.hits[key]
        while window and now - window[0] > 60:
            window.popleft()
        if len(window) >= self.per_minute:
            return False
        window.append(now)
        if len(self.hits) > 10_000:  # forget idle clients so the table can't grow forever
            for k in [k for k, w in self.hits.items() if not w or now - w[-1] > 60]:
                del self.hits[k]
        return True


class Metrics:
    def __init__(self) -> None:
        self.started = time.time()
        self.counters: dict[str, int] = defaultdict(int)

    def inc(self, name: str, n: int = 1) -> None:
        self.counters[name] += n


def create_app(settings: Settings | None = None, jarvis: Jarvis | None = None) -> FastAPI:
    settings = settings or get_settings()

    @contextlib.asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        j = jarvis or create_jarvis(settings)
        app.state.jarvis = j
        await j.start()
        recorder = asyncio.create_task(_record_metrics(j, app.state.metrics))
        try:
            yield
        finally:
            recorder.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await recorder
            await j.stop()

    app = FastAPI(title="JARVIS", version=__version__, lifespan=lifespan)
    app.state.metrics = Metrics()
    limiter = RateLimiter(settings.rate_limit_per_min)

    def j_(request: Request) -> Jarvis:
        return request.app.state.jarvis

    def authed(request: Request) -> None:
        if not settings.api_token:
            return
        header = request.headers.get("authorization", "")
        supplied = header.removeprefix("Bearer ").strip() or request.query_params.get("token", "")
        if not secrets.compare_digest(supplied, settings.api_token):
            raise HTTPException(401, "missing or invalid token")

    def rate_limited(request: Request) -> None:
        key = request.client.host if request.client else "unknown"
        if not limiter.allow(key):
            request.app.state.metrics.inc("jarvis_rate_limited_total")
            raise HTTPException(429, "slow down: rate limit reached")

    @app.middleware("http")
    async def limit_body(request: Request, call_next: Any) -> Any:
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > MAX_BODY_BYTES:
            return JSONResponse({"detail": "request body too large"}, status_code=413)
        return await call_next(request)

    @app.exception_handler(ValueError)
    async def value_error(_: Request, exc: ValueError) -> JSONResponse:
        return JSONResponse({"detail": str(exc)}, status_code=400)

    # ---------------------------------------------------------------- pages + health
    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/healthz")
    async def healthz() -> dict[str, str]:
        return {"status": "ok", "version": __version__}

    @app.get("/api/status", dependencies=[Depends(authed)])
    async def status(request: Request) -> dict[str, Any]:
        j = j_(request)
        return {
            "version": __version__,
            "mode": j.agent.mode,
            "model": j.settings.model if j.agent.mode == "online" else None,
            "provider": j.settings.provider,
            "needs_key": j.settings.needs_key,
            "key_name": j.settings.api_key_name,
            "approval_mode": j.settings.approval_mode.value,
            "tools": len(j.registry),
            "facts": j.memory.count_facts(),
            "reminders": len(j.memory.pending_reminders()),
            "pending_approvals": len(j.gate.pending()),
            "uptime_s": round(time.time() - request.app.state.metrics.started),
            "system": await asyncio.to_thread(snapshot),
        }

    # ---------------------------------------------------------------- chat
    @app.post("/api/chat", dependencies=[Depends(authed), Depends(rate_limited)])
    async def chat(body: ChatIn, request: Request) -> dict[str, Any]:
        if not body.message.strip() and not body.images:
            raise HTTPException(422, "message or image required")
        result = await j_(request).agent.run(
            body.message, body.session_id, [i.model_dump() for i in body.images]
        )
        return result.to_dict()

    @app.get("/api/history/{session_id}", dependencies=[Depends(authed)])
    async def get_history(
        session_id: str, request: Request, limit: int = Query(60, ge=1, le=500)
    ) -> dict[str, Any]:
        return {"messages": j_(request).memory.transcript(session_id, limit)}

    @app.delete("/api/history/{session_id}", dependencies=[Depends(authed)])
    async def clear_history(session_id: str, request: Request) -> dict[str, int]:
        return {"deleted": j_(request).memory.clear_history(session_id)}

    # ---------------------------------------------------------------- first-run setup
    @app.post("/api/setup/key", dependencies=[Depends(authed)])
    async def save_key(body: ApiKeyIn, request: Request) -> dict[str, Any]:
        """Check an API key, save it to .env and switch Jarvis online without a restart."""
        host = request.client.host if request.client else ""
        if not settings.api_token and host not in LOCAL_HOSTS:
            raise HTTPException(403, "the API key can only be set from this computer")
        j = j_(request)
        key = body.api_key
        warning = None
        if j.settings.provider == "gemini":
            try:
                problem = await gemini.verify_key(key, j.settings.model)
            except Exception as exc:  # no network: save anyway, say it wasn't checked
                problem, warning = (
                    None,
                    f"couldn't reach Google to check the key ({type(exc).__name__})",
                )
            if problem == "Google rejected this API key":
                raise HTTPException(400, "Google rejected this API key. Check it and try again.")
            if problem:
                warning = problem
        try:
            set_env_value(j.settings.env_path, j.settings.api_key_name, key)
        except OSError as exc:
            raise HTTPException(500, f"couldn't write {j.settings.env_path}: {exc}") from exc
        if j.settings.provider == "gemini":
            j.settings.google_api_key = key
        else:
            j.settings.anthropic_api_key = key
        j.settings.force_offline = False
        j.agent.llm = make_llm(j.settings)
        j.bus.emit("mode.changed", mode=j.agent.mode, model=j.settings.model)
        log.info("API key saved to %s; now %s", j.settings.env_path, j.agent.mode)
        return {
            "ok": True,
            "mode": j.agent.mode,
            "model": j.settings.model,
            "saved_to": str(j.settings.env_path),
            "warning": warning,
        }

    # ---------------------------------------------------------------- tools + approvals
    @app.get("/api/tools", dependencies=[Depends(authed)])
    async def tools(request: Request) -> list[dict[str, Any]]:
        return j_(request).registry.describe()

    @app.get("/api/approvals", dependencies=[Depends(authed)])
    async def approvals(request: Request) -> list[dict[str, Any]]:
        return j_(request).gate.pending()

    @app.post("/api/approvals/{approval_id}", dependencies=[Depends(authed)])
    async def decide(approval_id: str, body: ApprovalIn, request: Request) -> dict[str, bool]:
        if not j_(request).gate.resolve(approval_id, body.approved, body.always):
            raise HTTPException(404, "no such pending approval")
        return {"ok": True}

    # ---------------------------------------------------------------- memory
    @app.get("/api/memory", dependencies=[Depends(authed)])
    async def memory(
        request: Request, q: str | None = None, limit: int = Query(100, ge=1, le=500)
    ) -> list[dict[str, Any]]:
        store = j_(request).memory
        facts = store.recall(q, k=min(limit, 20)) if q else store.list_facts(limit)
        return [f.to_dict() for f in facts]

    @app.post("/api/memory", dependencies=[Depends(authed)], status_code=201)
    async def add_memory(body: FactIn, request: Request) -> dict[str, Any]:
        fact, created = j_(request).memory.remember(body.text, body.category, source="api")
        return {**fact.to_dict(), "created": created}

    @app.delete("/api/memory/{fact_id}", dependencies=[Depends(authed)])
    async def delete_memory(fact_id: int, request: Request) -> dict[str, bool]:
        if not j_(request).memory.forget(fact_id):
            raise HTTPException(404, "no such memory")
        return {"ok": True}

    # ---------------------------------------------------------------- reminders
    @app.get("/api/reminders", dependencies=[Depends(authed)])
    async def reminders(request: Request) -> list[dict[str, Any]]:
        return j_(request).memory.pending_reminders()

    @app.delete("/api/reminders/{reminder_id}", dependencies=[Depends(authed)])
    async def cancel(reminder_id: int, request: Request) -> dict[str, bool]:
        if not j_(request).memory.cancel_reminder(reminder_id):
            raise HTTPException(404, "no such pending reminder")
        return {"ok": True}

    # ---------------------------------------------------------------- traces + metrics
    @app.get("/api/runs", dependencies=[Depends(authed)])
    async def runs(request: Request, limit: int = Query(50, ge=1, le=500)) -> list[dict[str, Any]]:
        return j_(request).memory.runs(limit)

    @app.get("/api/runs/{run_id}", dependencies=[Depends(authed)])
    async def run_detail(run_id: str, request: Request) -> dict[str, Any]:
        detail = j_(request).memory.run_detail(run_id)
        if detail is None:
            raise HTTPException(404, "no such run")
        return detail

    @app.get("/api/stats", dependencies=[Depends(authed)])
    async def stats(request: Request) -> dict[str, Any]:
        return j_(request).memory.stats()

    @app.get("/metrics", response_class=PlainTextResponse)
    async def metrics(request: Request) -> str:
        j, m = j_(request), request.app.state.metrics
        lines = [
            "# TYPE jarvis_uptime_seconds gauge",
            f"jarvis_uptime_seconds {time.time() - m.started:.0f}",
            "# TYPE jarvis_event_subscribers gauge",
            f"jarvis_event_subscribers {j.bus.subscriber_count}",
            "# TYPE jarvis_events_dropped_total counter",
            f"jarvis_events_dropped_total {j.bus.dropped}",
            "# TYPE jarvis_facts gauge",
            f"jarvis_facts {j.memory.count_facts()}",
        ]
        typed: set[str] = set()
        for name, value in sorted(m.counters.items()):
            base = name.split("{")[0]
            if base not in typed:
                typed.add(base)
                lines.append(f"# TYPE {base} counter")
            lines.append(f"{name} {value}")
        return "\n".join(lines) + "\n"

    # ---------------------------------------------------------------- websocket
    @app.websocket("/ws")
    async def ws(socket: WebSocket, session_id: str = "default", token: str = "") -> None:
        if settings.api_token and not secrets.compare_digest(token, settings.api_token):
            await socket.close(code=4401)
            return
        if not SESSION_RE.fullmatch(session_id):
            await socket.close(code=4400)
            return
        await socket.accept()
        j: Jarvis = socket.app.state.jarvis
        mine = [p for p in j.gate.pending() if p["session_id"] == session_id]
        await socket.send_json(
            {
                "type": "hello",
                "data": {
                    "mode": j.agent.mode,
                    "model": j.settings.model if j.agent.mode == "online" else None,
                    "needs_key": j.settings.needs_key,
                    "key_name": j.settings.api_key_name,
                    "provider": j.settings.provider,
                    "pending": mine,
                },
            }
        )

        async def error(message: str) -> None:
            await socket.send_json({"type": "error", "data": {"message": message[:300]}})

        async with j.bus.subscribe() as queue:
            pump = asyncio.create_task(_pump(socket, queue, session_id))
            tasks: set[asyncio.Task[Any]] = set()
            try:
                while True:
                    raw = await socket.receive_text()
                    if len(raw) > MAX_BODY_BYTES:
                        await error("message too large")
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        await error("frames must be JSON objects")
                        continue
                    if not isinstance(msg, dict):
                        await error("frames must be JSON objects")
                        continue
                    kind = msg.get("type")
                    if kind == "chat":
                        key = f"ws:{socket.client.host if socket.client else '?'}"
                        if not limiter.allow(key):
                            await error("rate limit reached")
                            continue
                        try:
                            body = ChatIn(
                                message=msg.get("text") or "",
                                session_id=session_id,
                                images=msg.get("images") or [],
                            )
                        except (ValueError, TypeError) as exc:
                            await error(str(exc))
                            continue
                        if not body.message.strip() and not body.images:
                            await error("message or image required")
                            continue
                        task = asyncio.create_task(
                            j.agent.run(
                                body.message, session_id, [i.model_dump() for i in body.images]
                            )
                        )
                        tasks.add(task)
                        task.add_done_callback(tasks.discard)
                    elif kind == "approve":
                        # a client may only answer approvals raised in its own session
                        if not j.gate.resolve(
                            str(msg.get("id")),
                            msg.get("approved") is True,
                            msg.get("always") is True,
                            session_id=session_id,
                        ):
                            await error("no such pending approval in this session")
                    elif kind == "ping":
                        await socket.send_json({"type": "pong", "data": {}})
                    else:
                        await error(f"unknown frame type {str(kind)[:40]!r}")
            except WebSocketDisconnect:
                pass
            finally:
                pump.cancel()
                with contextlib.suppress(asyncio.CancelledError, WebSocketDisconnect, RuntimeError):
                    await pump

    return app


async def _pump(socket: WebSocket, queue: asyncio.Queue[Event], session_id: str) -> None:
    while True:
        event = await queue.get()
        if event.session_id not in (None, session_id):
            continue
        await socket.send_json(
            {"type": event.type, "run_id": event.run_id, "data": event.data, "ts": event.ts}
        )


def _label(value: object) -> str:
    """Prometheus label values must not carry quotes, backslashes or newlines."""
    return re.sub(r"[^\w.-]", "_", str(value))[:64]


async def _record_metrics(j: Jarvis, metrics: Metrics) -> None:
    async with j.bus.subscribe() as queue:
        while True:
            event = await queue.get()
            if event.type == "run.finished":
                metrics.inc(
                    f'jarvis_runs_total{{status="ok",mode="{_label(event.data.get("mode"))}"}}'
                )
                usage = event.data.get("usage", {})
                metrics.inc("jarvis_input_tokens_total", usage.get("input_tokens", 0))
                metrics.inc("jarvis_output_tokens_total", usage.get("output_tokens", 0))
            elif event.type == "run.failed":
                metrics.inc('jarvis_runs_total{status="failed"}')
            elif event.type == "tool.finished":
                metrics.inc(
                    f'jarvis_tool_calls_total{{tool="{_label(event.data.get("name"))}",'
                    f'ok="{str(event.data.get("ok")).lower()}"}}'
                )
            elif event.type == "reminder.fired":
                metrics.inc("jarvis_reminders_fired_total")


def factory() -> FastAPI:
    """Uvicorn entry point: ``uvicorn jarvis.server.app:factory --factory``."""
    from jarvis.server.command_centre import router as cc_router

    app = create_app()
    app.include_router(cc_router)
    return app
