"""Natural-language time expressions -> timestamps.

Handles what people actually say to an assistant:
"in 10 minutes", "in an hour and a half", "at 5pm", "at 17:30", "tomorrow at 9am",
"tonight", "every day at 8am", "every 2 hours", "every monday at 9".
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime, timedelta

_UNITS = {
    "s": 1,
    "sec": 1,
    "secs": 1,
    "second": 1,
    "seconds": 1,
    "m": 60,
    "min": 60,
    "mins": 60,
    "minute": 60,
    "minutes": 60,
    "h": 3600,
    "hr": 3600,
    "hrs": 3600,
    "hour": 3600,
    "hours": 3600,
    "d": 86400,
    "day": 86400,
    "days": 86400,
    "w": 604800,
    "week": 604800,
    "weeks": 604800,
}
_WORDNUM = {
    "a": 1,
    "an": 1,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "ten": 10,
    "fifteen": 15,
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "half an": 0.5,
    "a couple of": 2,
    "a few": 3,
}
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
_WORDS = (
    r"half an|a couple of|a few|an|a|one|two|three|four|five|six|ten|fifteen|twenty|"
    r"thirty|forty|fifty"
)
_LONG_UNIT = r"seconds?|secs?|minutes?|mins?|hours?|hrs?|days?|weeks?"
# digits may use short units ("10m"); spelled numbers need a space and a full unit, so the
# "an d" inside "and" is never read as "one day"
_DURATION = re.compile(
    rf"\b(?:(\d+(?:\.\d+)?)\s*({_LONG_UNIT}|[smhdw])|({_WORDS})\s+({_LONG_UNIT}))\b", re.I
)
_CLOCK = re.compile(r"\b(?:at\s+)?(\d{1,2})(?::(\d{2}))?\s*(am|pm)?\b", re.I)


class TimeParseError(ValueError):
    pass


MAX_AHEAD_S = 10 * 365 * 86400
# Stored in ``every_s`` to mean "every weekday (Mon-Fri) at the same time" rather than a fixed gap.
WEEKDAYS_EVERY = -1.0


def next_weekday_after(ts: float, after: float) -> float:
    """The next Mon-Fri occurrence of ``ts``'s clock time that is later than ``after``."""
    due = datetime.fromtimestamp(ts)
    while due.timestamp() <= after or due.weekday() >= 5:
        due += timedelta(days=1)
    return due.timestamp()


@dataclass(slots=True, frozen=True)
class When:
    due: datetime
    every_s: float | None = None

    def describe(self, now: datetime) -> str:
        delta = (self.due - now).total_seconds()
        rel = humanize_seconds(delta)
        stamp = self.due.strftime("%a %d %b %H:%M")
        if self.every_s == WEEKDAYS_EVERY:
            rep = ", repeating every weekday"
        elif self.every_s:
            rep = f", repeating every {humanize_seconds(self.every_s)}"
        else:
            rep = ""
        return f"{stamp} (in {rel}){rep}"


def humanize_seconds(seconds: float) -> str:
    seconds = max(0, int(round(seconds)))
    parts = []
    for name, size in (("day", 86400), ("hour", 3600), ("minute", 60), ("second", 1)):
        if seconds >= size:
            n, seconds = divmod(seconds, size)
            parts.append(f"{n} {name}{'s' if n != 1 else ''}")
        if len(parts) == 2:
            break
    return " ".join(parts) or "0 seconds"


def _num(token: str) -> float:
    token = token.lower()
    return float(_WORDNUM[token]) if token in _WORDNUM else float(token)


def parse_duration(text: str) -> float | None:
    """Seconds described by the text, or None. Absurd values raise TimeParseError."""
    total = _parse_duration(text)
    if total is not None and total > MAX_AHEAD_S:
        raise TimeParseError("that's more than 10 years away")
    return total


def _parse_duration(text: str) -> float | None:
    """Sum every "<n> <unit>" in the text; "and a half" adds half of the last unit."""
    total, last_unit = 0.0, 0
    for m in _DURATION.finditer(text):
        number, unit_name = (m.group(1), m.group(2)) if m.group(1) else (m.group(3), m.group(4))
        unit = _UNITS[unit_name.lower()]
        total += _num(number) * unit
        last_unit = unit
    if total and re.search(r"and a half", text, re.I):
        total += last_unit / 2
    return total or None


def _clock(text: str) -> tuple[int, int] | None:
    for m in _CLOCK.finditer(text):
        hour, minute, ampm = int(m.group(1)), int(m.group(2) or 0), (m.group(3) or "").lower()
        has_at = m.group(0).lower().startswith("at")
        if not (ampm or m.group(2) or has_at):
            continue  # a bare number like "2" in "every 2 hours" is not a clock time
        if ampm == "pm" and hour < 12:
            hour += 12
        if ampm == "am" and hour == 12:
            hour = 0
        if hour > 23 or minute > 59:
            raise TimeParseError(f"invalid time of day in {text!r}")
        return hour, minute
    return None


def parse_when(text: str, now: datetime | None = None) -> When:
    now = now or datetime.now()
    when = _parse_when(text, now)
    if (when.due - now).total_seconds() > MAX_AHEAD_S:
        raise TimeParseError("that's more than 10 years away")
    return when


def _parse_when(text: str, now: datetime) -> When:
    raw = text.strip().lower()
    if not raw:
        raise TimeParseError("empty time expression")

    # Recurring: "every 2 hours", "every day at 8am", "every monday at 9"
    if raw.startswith("every") or " every " in f" {raw} ":
        rest = raw.split("every", 1)[1]
        if re.search(r"\b(weekday|work ?day|business day)s?\b", rest):
            hm = _clock(rest) or (9, 0)
            due = now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
            first = next_weekday_after(due.timestamp(), now.timestamp() - 1)
            if first <= now.timestamp():
                first = next_weekday_after(first, now.timestamp())
            return When(datetime.fromtimestamp(first), WEEKDAYS_EVERY)
        for i, day in enumerate(_WEEKDAYS):
            if day in rest:
                hm = _clock(rest) or (9, 0)
                due = now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
                due += timedelta(days=(i - now.weekday()) % 7)
                if due <= now:
                    due += timedelta(days=7)
                return When(due, 7 * 86400)
        if re.search(r"\b(day|morning|evening|night)\b", rest):
            default = {"morning": (8, 0), "evening": (18, 0), "night": (21, 0)}
            word = next((w for w in default if w in rest), None)
            hm = _clock(rest) or default.get(word or "", (9, 0))
            due = now.replace(hour=hm[0], minute=hm[1], second=0, microsecond=0)
            if due <= now:
                due += timedelta(days=1)
            return When(due, 86400)
        interval = parse_duration(rest) or (
            _UNITS.get(rest.strip().split()[0].rstrip("s")) if rest.strip() else None
        )
        if not interval or interval < 60:
            raise TimeParseError(
                f"can't understand repetition {text!r}; try 'every day at 8am', "
                "'every weekday at 8am', 'every monday at 9' or 'every 2 hours'"
            )
        return When(now + timedelta(seconds=interval), float(interval))

    # Relative: "in 10 minutes", "10m", "an hour and a half from now"
    if not re.search(r"\b(at|tomorrow|tonight|today)\b", raw) or raw.startswith("in "):
        seconds = parse_duration(raw)
        if seconds:
            return When(now + timedelta(seconds=seconds))

    day_offset = 1 if "tomorrow" in raw else 0
    at = _clock(raw)
    if at is None and "tonight" in raw:
        at = (20, 0)
    if at is None and "morning" in raw:
        at = (8, 0)
    if at is None and day_offset:
        at = (9, 0)
    if at is None:
        for i, day in enumerate(_WEEKDAYS):
            if day in raw:
                due = now.replace(hour=9, minute=0, second=0, microsecond=0)
                due += timedelta(days=(i - now.weekday()) % 7 or 7)
                return When(due)
        raise TimeParseError(f"can't understand time {text!r}")
    due = now.replace(hour=at[0], minute=at[1], second=0, microsecond=0) + timedelta(
        days=day_offset
    )
    if due <= now and not day_offset:
        due += timedelta(days=1)  # "at 9am" said at 10am means tomorrow
    return When(due)
