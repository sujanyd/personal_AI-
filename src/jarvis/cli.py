"""Command line: ``jarvis app | serve | chat | ask | tools | stats | mcp``."""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import logging
import sys
from typing import TYPE_CHECKING

from rich.console import Console
from rich.prompt import Prompt
from rich.table import Table

from jarvis import __version__
from jarvis.config import get_settings

if TYPE_CHECKING:  # pragma: no cover
    from jarvis.app import Jarvis

console = Console()


async def _watch(j: Jarvis, session_id: str, stop: asyncio.Event) -> None:
    """Print live events and answer approval requests on the terminal."""
    async with j.bus.subscribe() as queue:
        while not stop.is_set():
            try:
                ev = await asyncio.wait_for(queue.get(), 0.2)
            except TimeoutError:
                continue
            if ev.session_id not in (None, session_id):
                continue
            d = ev.data
            if ev.type == "tool.started":
                console.print(f"  [cyan]⚙ {d['name']}[/] [dim]{json.dumps(d['args'])[:120]}[/]")
            elif ev.type == "tool.finished":
                mark = "[green]✓[/]" if d["ok"] else "[red]✗[/]"
                console.print(f"  {mark} [dim]{d['name']} · {d['ms']:.0f} ms[/]")
            elif ev.type == "approval.requested":
                console.print(f"\n[bold yellow]⚠ {d['tool']} ({d['risk']})[/] wants to run with:")
                console.print_json(json.dumps(d["args"]))
                answer = await asyncio.to_thread(
                    Prompt.ask,
                    "Allow? [y]es / [a]lways this session / [n]o",
                    choices=["y", "a", "n"],
                    default="n",
                )
                j.gate.resolve(d["id"], answer in {"y", "a"}, answer == "a")
            elif ev.type == "reminder.fired":
                console.print(f"\n[bold magenta]⏰ {d['text']}[/]")
                if d.get("result"):
                    console.print(f"[bold cyan]JARVIS[/] {d['result']}")
            elif ev.type == "notice":
                console.print(f"[yellow]{d['message']}[/]")


async def _chat(once: str | None = None) -> None:
    from jarvis.app import create_jarvis

    j = create_jarvis()
    await j.start()
    stop = asyncio.Event()
    me = j.settings.conversation_id
    watcher = asyncio.create_task(_watch(j, me, stop))
    try:
        if once:
            result = await j.agent.run(once, me)
            console.print(f"[bold cyan]JARVIS[/] {result.text}")
            return
        console.print(
            f"[bold cyan]J.A.R.V.I.S.[/] v{__version__} · [green]{j.agent.mode}[/] · "
            f"{len(j.registry)} tools · type 'exit' to quit\n"
        )
        while True:
            try:
                text = await asyncio.to_thread(Prompt.ask, "[bold]you[/]")
            except (EOFError, KeyboardInterrupt):
                break
            if text.strip().lower() in {"exit", "quit", "bye"}:
                break
            if not text.strip():
                continue
            with console.status("[cyan]thinking…[/]", spinner="dots"):
                result = await j.agent.run(text, me)
            console.print(f"[bold cyan]JARVIS[/] {result.text}  [dim]({result.ms:.0f} ms)[/]\n")
    finally:
        stop.set()
        with contextlib.suppress(asyncio.CancelledError):
            await watcher
        await j.stop()


def _tools() -> None:
    from jarvis.tools.base import build_registry

    table = Table(title="JARVIS tools")
    for col in ("tool", "risk", "description"):
        table.add_column(col)
    colours = {"safe": "green", "confirm": "yellow", "danger": "red"}
    for t in build_registry(get_settings().plugins_dir).describe():
        table.add_row(t["name"], f"[{colours[t['risk']]}]{t['risk']}[/]", t["description"])
    console.print(table)


def _stats() -> None:
    from jarvis.memory.store import MemoryStore

    s = get_settings()
    console.print_json(json.dumps(MemoryStore(s.db_path).stats()))


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="jarvis", description="Your personal AI assistant")
    parser.add_argument("--version", action="version", version=__version__)
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd")
    app = sub.add_parser("app", help="open Jarvis in its own desktop window")
    app.add_argument("--port", type=int)
    serve = sub.add_parser("serve", help="start the HUD + API server (open it in a browser)")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int)
    sub.add_parser("chat", help="talk to Jarvis in the terminal")
    ask = sub.add_parser("ask", help="ask one question and exit")
    ask.add_argument("text", nargs="+")
    sub.add_parser("tools", help="list available tools")
    sub.add_parser("stats", help="usage statistics from the trace store")
    sub.add_parser("mcp", help="serve Jarvis' tools to other AI apps over MCP (stdio)")
    args = parser.parse_args(argv)

    from logging.handlers import RotatingFileHandler

    log_dir = get_settings().data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        handlers=[
            logging.StreamHandler(sys.stderr),
            RotatingFileHandler(
                log_dir / "jarvis.log", maxBytes=2_000_000, backupCount=3, encoding="utf-8"
            ),
        ],
    )
    if args.cmd == "app":
        from jarvis.desktop import run_app

        sys.exit(run_app(args.port))
    elif args.cmd == "serve":
        import uvicorn

        s = get_settings()
        uvicorn.run(
            "jarvis.server.app:factory",
            factory=True,
            host=args.host or s.host,
            port=args.port or s.port,
            log_level="info",
        )
    elif args.cmd == "ask":
        logging.getLogger().setLevel(logging.WARNING)
        asyncio.run(_chat(" ".join(args.text)))
    elif args.cmd == "tools":
        _tools()
    elif args.cmd == "stats":
        _stats()
    elif args.cmd == "mcp":
        from jarvis.mcp_server import serve_stdio

        serve_stdio()
    else:
        logging.getLogger().setLevel(logging.WARNING)
        asyncio.run(_chat())


if __name__ == "__main__":  # pragma: no cover
    main()
