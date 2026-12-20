"""`jarvis app`: port choice and the fallback when pywebview is missing."""

import socket

from jarvis import desktop


def test_port_helpers():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        assert not desktop.port_is_free("127.0.0.1", busy)
    assert desktop.port_is_free("127.0.0.1", desktop.free_port("127.0.0.1"))
    assert not desktop.is_jarvis("http://127.0.0.1:9")


def test_reuses_a_running_jarvis_and_falls_back_to_the_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(desktop, "port_is_free", lambda h, p: False)
    monkeypatch.setattr(desktop, "is_jarvis", lambda url: True)
    monkeypatch.setattr(desktop.webbrowser, "open", opened.append)

    def no_webview(name, *a, **k):
        if name == "webview":
            raise ImportError(name)
        return real_import(name, *a, **k)

    def stop_sleeping(_):
        raise KeyboardInterrupt

    import builtins

    real_import = builtins.__import__
    monkeypatch.setattr(builtins, "__import__", no_webview)
    monkeypatch.setattr(desktop.time, "sleep", stop_sleeping)
    assert desktop.run_app(8765) == 0
    assert opened == ["http://127.0.0.1:8765"]


def test_window_api_opens_browser(monkeypatch):
    opened = []
    monkeypatch.setattr(desktop.webbrowser, "open", lambda u: opened.append(u) or True)
    assert desktop.WindowApi("http://127.0.0.1:1").open_in_browser() is True
    assert opened == ["http://127.0.0.1:1"]
