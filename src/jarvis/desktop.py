"""Jarvis as a desktop app: the HUD in its own native window instead of a browser tab.

``jarvis app`` starts the server on a background thread, waits until it answers, and opens a
native window (pywebview: WebKit on macOS, Edge WebView2 on Windows, GTK/Qt on Linux).
Closing the window shuts the server down. If pywebview isn't installed, the HUD opens in the
default browser instead, so the command always does something useful.
"""

from __future__ import annotations

import contextlib
import logging
import socket
import threading
import time
import webbrowser

import httpx

from jarvis.config import get_settings

log = logging.getLogger(__name__)

WINDOW_TITLE = "J.A.R.V.I.S."


def port_is_free(host: str, port: int) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            s.bind((host, port))
        except OSError:
            return False
    return True


def free_port(host: str) -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind((host, 0))
        return int(s.getsockname()[1])


def is_jarvis(url: str) -> bool:
    try:
        return httpx.get(f"{url}/healthz", timeout=1.5).json().get("status") == "ok"
    except (httpx.HTTPError, ValueError, AttributeError):
        return False


def wait_until_up(url: str, timeout_s: float = 30.0) -> bool:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if is_jarvis(url):
            return True
        time.sleep(0.2)
    return False


class BackgroundServer:
    """Uvicorn on a daemon thread, stoppable from the main thread."""

    def __init__(self, host: str, port: int) -> None:
        import uvicorn

        config = uvicorn.Config(
            "jarvis.server.app:factory", factory=True, host=host, port=port, log_level="warning"
        )
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, name="jarvis-server", daemon=True)

    def start(self) -> None:
        self.thread.start()

    def stop(self) -> None:
        self.server.should_exit = True
        self.thread.join(timeout=10)


class WindowApi:
    """Functions the HUD can call from the app window (``window.pywebview.api``)."""

    def __init__(self, url: str) -> None:
        self._url = url

    def open_in_browser(self) -> bool:
        """Voice input needs Chrome or Edge, so the HUD offers to reopen itself there."""
        return webbrowser.open(self._url)


def run_app(port: int | None = None) -> int:
    settings = get_settings()
    host = "127.0.0.1"
    wanted = port or settings.port
    server: BackgroundServer | None = None

    if port_is_free(host, wanted):
        chosen = wanted
    elif is_jarvis(f"http://{host}:{wanted}"):
        chosen = wanted  # `jarvis serve` is already running: just open a window onto it
        log.info("Jarvis is already running on port %d; opening a window onto it", wanted)
    else:
        chosen = free_port(host)
        log.info("Port %d is busy; using %d", wanted, chosen)

    url = f"http://{host}:{chosen}"
    if not is_jarvis(url):
        server = BackgroundServer(host, chosen)
        server.start()
        if not wait_until_up(url):
            server.stop()
            print("Jarvis didn't start in time. Run `jarvis serve -v` to see why.")  # noqa: T201
            return 1

    try:
        try:
            import webview
        except ImportError:
            print(  # noqa: T201
                "The app window needs pywebview (pip install 'jarvis-assistant[desktop]'). "
                f"Opening {url} in your browser instead; press Ctrl+C to stop."
            )
            webbrowser.open(url)
            with contextlib.suppress(KeyboardInterrupt):
                while True:
                    time.sleep(1)
            return 0

        webview.create_window(
            WINDOW_TITLE,
            url,
            js_api=WindowApi(url),
            width=1320,
            height=860,
            min_size=(900, 620),
            background_color="#05080f",
            text_select=True,
        )
        webview.start()
        return 0
    finally:
        if server is not None:
            server.stop()
