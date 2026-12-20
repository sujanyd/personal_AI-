import pytest

from jarvis.cli import main
from jarvis.tools import system


async def test_system_status_and_processes(registry, ctx):
    res = await registry.get("system_status").run({}, ctx)
    assert res.ok and "CPU" in res.content and 0 <= res.data["ram_percent"] <= 100
    top = await registry.get("top_processes").run({"limit": 3, "sort_by": "cpu"}, ctx)
    assert top.ok and len(top.data["processes"]) <= 3
    assert not (await registry.get("top_processes").run({"sort_by": "disk"}, ctx)).ok


async def test_kill_process_errors(registry, ctx):
    assert "No process" in (await registry.get("kill_process").run({"pid": 99999999}, ctx)).content


async def test_open_url(registry, ctx, monkeypatch):
    opened = []
    monkeypatch.setattr(system.webbrowser, "open", lambda url, new=0: opened.append(url) or True)
    assert (await registry.get("open_url").run({"url": "github.com"}, ctx)).ok
    assert opened == ["https://github.com"]
    assert not (await registry.get("open_url").run({"url": "javascript:alert(1)"}, ctx)).ok
    assert not (await registry.get("open_url").run({"url": "file:///etc/passwd"}, ctx)).ok


def test_app_command(monkeypatch):
    assert system.app_command("Safari", "Darwin") == ["open", "-a", "Safari"]
    assert system.app_command("notepad", "Windows")[:3] == ["cmd", "/c", "start"]
    monkeypatch.setattr(system.shutil, "which", lambda n: None)
    with pytest.raises(FileNotFoundError):
        system.app_command("nothing-here", "Linux")


async def test_open_app_rejects_injection(registry, ctx):
    assert not (await registry.get("open_app").run({"name": "calc; rm -rf ~"}, ctx)).ok


async def test_memory_and_reminder_tools(registry, ctx):
    run = lambda n, **a: registry.get(n).run(a, ctx)  # noqa: E731
    saved = await run(
        "remember", fact="User's gym days are Monday and Thursday", category="general"
    )
    assert saved.ok and saved.data["created"]
    assert "gym" in (await run("recall", query="when do I go to the gym")).content
    assert (await run("forget", fact_id=saved.data["id"])).ok
    assert not (await run("forget", fact_id=saved.data["id"])).ok
    assert not (await run("forget")).ok
    assert (await run("recall", query="anything")).content == "Nothing relevant in memory."

    assert (await run("list_reminders")).content == "No pending reminders."
    r = await run("set_reminder", text="call the bank", when="tomorrow at 10am")
    assert r.ok and "#1" in r.content
    routine = await run("create_routine", instruction="summarise my day", when="every day at 9pm")
    assert routine.ok and routine.data["every_s"] == 86400
    listing = (await run("list_reminders")).content
    assert (
        "call the bank" in listing and "run: summarise my day" in listing and "(repeats)" in listing
    )
    assert not (await run("set_reminder", text="x", when="someday maybe")).ok
    assert (await run("cancel_reminder", reminder_id=1)).ok
    assert not (await run("cancel_reminder", reminder_id=1)).ok


def test_cli_tools_and_ask(capsys, monkeypatch, settings):
    monkeypatch.setattr("jarvis.cli.get_settings", lambda: settings)
    monkeypatch.setattr("jarvis.app.get_settings", lambda: settings)
    main(["tools"])
    assert "run_command" in capsys.readouterr().out
    main(["ask", "what's", "9", "times", "9"])
    assert "81" in capsys.readouterr().out
    main(["stats"])
    assert '"runs": 1' in capsys.readouterr().out
