from datetime import datetime, timedelta

import pytest

from jarvis.timeparse import TimeParseError, humanize_seconds, parse_duration, parse_when

NOW = datetime(2026, 12, 20, 10, 0, 0)  # a Sunday


@pytest.mark.parametrize(
    "text,delta",
    [
        ("in 10 minutes", timedelta(minutes=10)),
        ("in an hour", timedelta(hours=1)),
        ("in 2 hours and 30 minutes", timedelta(hours=2, minutes=30)),
        ("in an hour and a half", timedelta(hours=1, minutes=30)),
        ("in 45 seconds", timedelta(seconds=45)),
        ("10m", timedelta(minutes=10)),
        ("in a couple of days", timedelta(days=2)),
    ],
)
def test_relative(text, delta):
    w = parse_when(text, NOW)
    assert w.due == NOW + delta and w.every_s is None


@pytest.mark.parametrize(
    "text,expected",
    [
        ("at 5pm", datetime(2026, 12, 20, 17, 0)),
        ("at 17:30", datetime(2026, 12, 20, 17, 30)),
        ("at 9am", datetime(2026, 12, 21, 9, 0)),  # already past today -> tomorrow
        ("tomorrow at 7:15am", datetime(2026, 12, 21, 7, 15)),
        ("tomorrow", datetime(2026, 12, 21, 9, 0)),
        ("tonight", datetime(2026, 12, 20, 20, 0)),
        ("at 12am", datetime(2026, 12, 21, 0, 0)),
        ("on friday", datetime(2026, 12, 25, 9, 0)),
    ],
)
def test_absolute(text, expected):
    assert parse_when(text, NOW).due == expected


@pytest.mark.parametrize(
    "text,due,every",
    [
        ("every day at 8am", datetime(2026, 12, 21, 8, 0), 86400),
        ("every morning", datetime(2026, 12, 21, 8, 0), 86400),
        ("every evening", datetime(2026, 12, 20, 18, 0), 86400),
        ("every 2 hours", datetime(2026, 12, 20, 12, 0), 7200),
        ("every monday at 9", datetime(2026, 12, 21, 9, 0), 604800),
        ("every sunday at 11am", datetime(2026, 12, 20, 11, 0), 604800),
    ],
)
def test_recurring(text, due, every):
    w = parse_when(text, NOW)
    assert (w.due, w.every_s) == (due, every)


@pytest.mark.parametrize("bad", ["", "whenever", "every 10 seconds", "at 25:00", "blah blah"])
def test_errors(bad):
    with pytest.raises(TimeParseError):
        parse_when(bad, NOW)


def test_helpers():
    assert parse_duration("3 hours 5 minutes") == 3 * 3600 + 300
    assert humanize_seconds(3725) == "1 hour 2 minutes"
    assert humanize_seconds(0) == "0 seconds"
    assert "repeating every 1 day" in parse_when("every day at 8am", NOW).describe(NOW)
