"""Pins the problems found by running Jarvis with demo data (offline brain)."""

import time
from datetime import datetime

import pytest

from jarvis.brain.router import route_one
from jarvis.memory.store import MemoryStore
from jarvis.timeparse import WEEKDAYS_EVERY, next_weekday_after, parse_when
from jarvis.tools.utility import resolve_timezone


@pytest.mark.parametrize(
    ("text", "tool", "args"),
    [
        ("what's the time in Tokyo", "get_time", {"timezone": "Tokyo"}),
        ("what time is it", "get_time", {}),
        ("I'm vegetarian", "remember", {"fact": "User is vegetarian", "category": "preference"}),
        (
            "I like strong black coffee",
            "remember",
            {"fact": "User likes strong black coffee", "category": "preference"},
        ),
        ("I live in Pune", "remember", {"fact": "User lives in Pune", "category": "general"}),
        ("what do you know about me", "recall", {"query": "user", "limit": 10}),
        ("do I eat meat", "recall", {"query": "eat meat"}),
        ("forget that I like coffee", "forget", {"query": "User likes coffee"}),
        ("read notes/todo.txt", "read_file", {"path": "notes/todo.txt"}),
        (
            "write hello world to hello.txt",
            "write_file",
            {"path": "hello.txt", "content": "hello world\n", "append": False},
        ),
        (
            "add buy eggs to notes/todo.txt",
            "write_file",
            {"path": "notes/todo.txt", "content": "buy eggs\n", "append": True},
        ),
        ("delete hello.txt", "delete_path", {"path": "hello.txt"}),
        ("find files containing dentist", "search_files", {"query": "dentist"}),
        ("roll two dice", "roll_dice", {"count": 2, "sides": 6}),
        ("roll a d20", "roll_dice", {"count": 1, "sides": 20}),
        ("what's using the most memory", "top_processes", {}),
        ("which processes are using the most cpu", "top_processes", {"sort_by": "cpu"}),
        ("run ls -la", "run_command", {"command": "ls -la"}),
        ("open calculator", "open_app", {"name": "calculator"}),
    ],
)
def test_routes(text, tool, args):
    r = route_one(text)
    assert (r.tool, r.args) == (tool, args)


def test_reminder_without_time_asks_when():
    r = route_one("remind me to buy milk")
    assert r.tool is None and "When should I remind you" in r.reply


def test_resolve_timezone_by_city_and_country():
    assert resolve_timezone("Tokyo")[0].key == "Asia/Tokyo"
    assert resolve_timezone("new york")[0].key == "America/New_York"
    assert resolve_timezone("India")[0].key == "Asia/Kolkata"
    with pytest.raises(Exception):
        resolve_timezone("Atlantis")


async def test_get_time_names_the_place(registry, ctx):
    res = await registry.get("get_time").run({"timezone": "Tokyo"}, ctx)
    assert res.ok and res.content.endswith("in Tokyo") and "JST" in res.content
    bad = await registry.get("get_time").run({"timezone": "Atlantis"}, ctx)
    assert not bad.ok


def test_every_weekday_skips_weekends():
    saturday = datetime(2026, 12, 19, 10, 0)
    w = parse_when("every weekday at 8am", saturday)
    assert w.every_s == WEEKDAYS_EVERY
    assert w.due == datetime(2026, 12, 21, 8, 0)  # Monday
    assert "every weekday" in w.describe(saturday)
    friday_8 = datetime(2026, 12, 25, 8, 0).timestamp()
    assert datetime.fromtimestamp(next_weekday_after(friday_8, friday_8)).weekday() == 0


def test_weekday_reminder_reschedules_to_next_weekday():
    store = MemoryStore(":memory:")
    due = datetime(2026, 12, 25, 8, 0).timestamp()  # a Friday in the past
    rid = store.add_reminder("standup", due, WEEKDAYS_EVERY)
    store.complete_reminder(rid, WEEKDAYS_EVERY, due)
    (rem,) = store.pending_reminders()
    nxt = datetime.fromtimestamp(rem["due_at"])
    assert nxt.weekday() < 5 and rem["due_at"] > time.time() and nxt.hour == 8
    store.close()


def test_unknown_repetition_suggests_formats():
    with pytest.raises(ValueError, match="every weekday"):
        parse_when("every blue moon", datetime(2026, 12, 19, 10))


async def test_recall_everything_lists_all_facts(registry, ctx):
    for fact in ("User's name is Sujan", "User is vegetarian"):
        await registry.get("remember").run({"fact": fact}, ctx)
    res = await registry.get("recall").run({"query": "user", "limit": 10}, ctx)
    assert res.ok and len(res.data["facts"]) == 2


def test_time_first_reminder():
    r = route_one("every weekday at 8am remind me to stand up")
    assert (r.tool, r.args) == (
        "set_reminder",
        {"text": "stand up", "when": "every weekday at 8am"},
    )
