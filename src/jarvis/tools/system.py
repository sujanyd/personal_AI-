"""System telemetry and desktop actions (open a URL, launch an app, manage processes)."""

from __future__ import annotations

import asyncio
import contextlib
import platform
import re
import shutil
import subprocess
import time
import webbrowser
from urllib.parse import urlparse

import psutil
from pydantic import BaseModel, Field

from jarvis.tools.base import Risk, ToolContext, ToolResult, tool


def _gb(n: float) -> str:
    return f"{n / 1e9:.1f} GB"


class NoArgs(BaseModel):
    pass


def snapshot() -> dict[str, object]:
    vm = psutil.virtual_memory()
    disk = psutil.disk_usage("/")
    battery = psutil.sensors_battery() if hasattr(psutil, "sensors_battery") else None
    return {
        "os": f"{platform.system()} {platform.release()}",
        "cpu_percent": psutil.cpu_percent(interval=0.2),
        "cpu_count": psutil.cpu_count(),
        "ram_percent": vm.percent,
        "ram_used": _gb(vm.used),
        "ram_total": _gb(vm.total),
        "disk_percent": disk.percent,
        "disk_free": _gb(disk.free),
        "battery_percent": round(battery.percent) if battery else None,
        "plugged_in": battery.power_plugged if battery else None,
        "uptime_h": round((time.time() - psutil.boot_time()) / 3600, 1),
    }


@tool("system_status", "CPU, memory, disk, battery and uptime of this computer", tags=("system",))
async def system_status(args: NoArgs, ctx: ToolContext) -> ToolResult:
    s = snapshot()
    text = (
        f"CPU {s['cpu_percent']}% across {s['cpu_count']} cores, RAM {s['ram_percent']}% "
        f"({s['ram_used']} of {s['ram_total']}), disk {s['disk_percent']}% used "
        f"({s['disk_free']} free), up {s['uptime_h']} h"
    )
    if s["battery_percent"] is not None:
        text += f", battery {s['battery_percent']}%{' charging' if s['plugged_in'] else ''}"
    return ToolResult.success(text, **s)


class TopArgs(BaseModel):
    limit: int = Field(5, ge=1, le=25)
    sort_by: str = Field("memory", pattern="^(memory|cpu)$")


@tool("top_processes", "The processes using the most memory or CPU", tags=("system",))
async def top_processes(args: TopArgs, ctx: ToolContext) -> ToolResult:
    procs = []
    for p in psutil.process_iter(["pid", "name", "memory_percent", "cpu_percent"]):
        info = p.info
        procs.append(
            {
                "pid": info["pid"],
                "name": info["name"] or "?",
                "memory": round(info["memory_percent"] or 0, 1),
                "cpu": round(info["cpu_percent"] or 0, 1),
            }
        )
    procs.sort(key=lambda p: -p[args.sort_by])
    top = procs[: args.limit]
    lines = [f"{p['name']} (pid {p['pid']}): {p['memory']}% mem, {p['cpu']}% cpu" for p in top]
    return ToolResult.success("\n".join(lines) or "no processes visible", processes=top)


class KillArgs(BaseModel):
    pid: int = Field(gt=1)


@tool("kill_process", "Terminate a process by pid", risk=Risk.DANGER, tags=("system",))
async def kill_process(args: KillArgs, ctx: ToolContext) -> ToolResult:
    try:
        proc = psutil.Process(args.pid)
        name = proc.name()
        proc.terminate()
    except psutil.NoSuchProcess:
        return ToolResult.error(f"No process with pid {args.pid}")
    except psutil.AccessDenied:
        return ToolResult.error(f"Not allowed to stop pid {args.pid}")
    return ToolResult.success(f"Sent terminate to {name} (pid {args.pid})")


class UrlArgs(BaseModel):
    url: str = Field(description="http(s) URL, or a site name like 'youtube.com'")


def normalise_url(url: str) -> str:
    url = url.strip()
    if re.match(r"^[a-z][a-z0-9+.-]*:(?!//)", url, re.I) and not re.match(r"^[\w.-]+:\d+", url):
        raise ValueError(f"refusing to open {url!r}: only http(s) URLs are allowed")  # javascript:
    if not re.match(r"^[a-z][a-z0-9+.-]*://", url, re.I):
        url = "https://" + url
    parsed = urlparse(url)
    if (
        parsed.scheme not in {"http", "https"}
        or not parsed.hostname
        or not re.fullmatch(r"[a-z0-9.-]+", parsed.hostname)
    ):
        raise ValueError(f"refusing to open {url!r}: only http(s) URLs are allowed")
    return url


@tool(
    "open_url",
    "Open a web page in the user's default browser",
    risk=Risk.CONFIRM,
    tags=("desktop",),
)
async def open_url(args: UrlArgs, ctx: ToolContext) -> ToolResult:
    try:
        url = normalise_url(args.url)
    except ValueError as exc:
        return ToolResult.error(str(exc))
    opened = webbrowser.open(url, new=2)
    return ToolResult.success(
        f"Opened {url}" if opened else f"No browser available; URL is {url}", url=url, opened=opened
    )


class AppArgs(BaseModel):
    name: str = Field(
        description="Application name, e.g. 'firefox', 'code', 'spotify'",
        pattern=r"^\w[\w .+-]{0,59}$",
    )


def app_command(name: str, system: str | None = None) -> list[str]:
    system = system or platform.system()
    if system == "Darwin":
        return ["open", "-a", name]
    if system == "Windows":
        return ["cmd", "/c", "start", "", name]
    exe = shutil.which(name) or shutil.which(name.lower().replace(" ", "-"))
    if exe:
        return [exe]
    if shutil.which("gtk-launch"):
        return ["gtk-launch", name.lower()]
    raise FileNotFoundError(f"couldn't find an application called {name!r}")


@tool("open_app", "Launch a desktop application by name", risk=Risk.CONFIRM, tags=("desktop",))
async def open_app(args: AppArgs, ctx: ToolContext) -> ToolResult:
    try:
        cmd = app_command(args.name)
        proc = await asyncio.create_subprocess_exec(
            *cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True
        )
        if cmd[:2] == ["open", "-a"]:  # macOS `open` exits fast; non-zero means no such app
            with contextlib.suppress(TimeoutError):
                if await asyncio.wait_for(proc.wait(), 5) != 0:
                    return ToolResult.error(f"couldn't find an application called {args.name!r}")
    except (FileNotFoundError, OSError) as exc:
        return ToolResult.error(str(exc))
    return ToolResult.success(f"Launching {args.name}", command=cmd)
