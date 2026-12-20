"""Offline brain: a deterministic intent router.

When there is no API key (or Claude is unreachable) Jarvis still works: this router maps an
utterance to a tool call with arguments, using ordered regex intents with slot extraction.
Compound requests ("what time is it and how's the weather in Paris") are split on
conjunctions and routed piece by piece. Routing accuracy is measured in ``evals/``.
"""

from __future__ import annotations

import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

Args = dict[str, Any]


@dataclass(slots=True)
class Route:
    tool: str | None
    args: Args = field(default_factory=dict)
    reply: str | None = None  # canned answer when no tool is needed
    intent: str = "unknown"
    text: str = ""


@dataclass(slots=True)
class Intent:
    name: str
    tool: str | None
    patterns: list[re.Pattern[str]]
    build: Callable[[re.Match[str], str], Args | None] = lambda m, t: {}
    reply: str | None = None


def _p(*patterns: str) -> list[re.Pattern[str]]:
    return [re.compile(p, re.I) for p in patterns]


def _clean(s: str | None) -> str:
    return (s or "").strip(" ?.!,'\"").strip()


def _g(m: re.Match[str], name: str) -> str:
    return _clean(m.groupdict().get(name))


_MATH_CHARS = re.compile(r"^[\d\s.+\-*/^()%x×÷,]+$")
_WORD_OPS = [
    (r"\bplus\b", "+"),
    (r"\bminus\b", "-"),
    (r"\btimes\b|\bmultiplied by\b", "*"),
    (r"\bdivided by\b|\bover\b", "/"),
    (r"\bto the power of\b|\bpower\b", "^"),
    (r"\bsquared\b", "^2"),
    (r"\bcubed\b", "^3"),
    (r"(\d)\s*x\s*(\d)", r"\1*\2"),
]


def to_expression(text: str) -> str | None:
    expr = text.lower()
    m = re.search(r"square root of\s+([\d.]+)", expr)
    if m:
        expr = expr.replace(m.group(0), f"sqrt({m.group(1)})")
    m = re.search(r"([\d.]+)\s*(?:%|percent)\s+of\s+([\d.]+)", expr)
    if m:
        expr = expr.replace(m.group(0), f"({m.group(1)}/100*{m.group(2)})")
    for pat, rep in _WORD_OPS:
        expr = re.sub(pat, rep, expr)
    expr = re.sub(r"^(what('?s| is)|calculate|compute|solve|how much is|evaluate)\s+", "", expr)
    expr = _clean(expr).replace(",", "")
    if not re.search(r"\d", expr):
        return None
    probe = re.sub(r"sqrt|\(|\)", "", expr)
    return expr if _MATH_CHARS.match(probe) else None


def _calc(m: re.Match[str], text: str) -> Args | None:
    expr = to_expression(text)
    return {"expression": expr} if expr else None


def _convert(m: re.Match[str], text: str) -> Args | None:
    return {
        "value": float(m.group("value")),
        "from_unit": m.group("src"),
        "to_unit": m.group("dst"),
    }


def _reminder(m: re.Match[str], text: str) -> Args | None:
    what, when = _g(m, "what"), _g(m, "when")
    what = re.sub(r"^(to|that|about)\s+", "", what)
    if not what or not when:
        return None
    return {"text": what, "when": when}


def _weather(m: re.Match[str], text: str) -> Args:
    city = _g(m, "city")
    city = re.sub(r"\b(today|tomorrow|right now|now|outside|like)\b", "", city, flags=re.I).strip()
    return {"city": city.title()} if city else {}


def _remember(m: re.Match[str], text: str) -> Args | None:
    fact = _g(m, "fact")
    if not fact:
        return None
    fact = re.sub(r"^(that)\s+", "", fact)
    fact = re.sub(r"\bmy\b", "user's", fact, flags=re.I)
    fact = re.sub(r"^i\s+", "user ", fact, flags=re.I)
    fact = re.sub(r"\bI\b", "user", fact)
    category = (
        "preference" if re.search(r"\b(like|love|prefer|hate|favou?rite)\b", fact) else "general"
    )
    return {"fact": fact[0].upper() + fact[1:], "category": category}


def _self_fact(m: re.Match[str], text: str) -> Args:
    thing, value = _g(m, "thing"), _g(m, "value")
    return {
        "fact": f"User's {thing} is {value}",
        "category": "person"
        if re.search(
            r"name|wife|husband|sister|brother|mother|father|"
            r"friend|boss|son|daughter",
            thing,
        )
        else "general",
    }


_VERB_3RD = {
    "like": "likes",
    "love": "loves",
    "prefer": "prefers",
    "hate": "hates",
    "enjoy": "enjoys",
    "dislike": "dislikes",
    "live": "lives",
    "work": "works",
    "study": "studies",
}


def _casual_fact(m: re.Match[str], text: str) -> Args | None:
    """ "I'm vegetarian", "I love jazz", "I live in Pune" -> a fact worth keeping."""
    groups = m.groupdict()
    what = _g(m, "what")
    if not what:
        return None
    what = re.sub(r"\bmy\b", "user's", what, flags=re.I)
    if groups.get("verb"):
        verb = groups["verb"].lower()
        fact = f"User {_VERB_3RD.get(verb, verb)} {what}"
        category = (
            "preference"
            if verb in {"like", "love", "prefer", "hate", "enjoy", "dislike"}
            else "general"
        )
    elif groups.get("have"):
        fact, category = f"User has {what}", "general"
    else:
        fact, category = f"User is {what}", "general"
    if re.search(r"vegetarian|vegan|allergic|pescatarian|halal|kosher|gluten", fact, re.I):
        category = "preference"
    return {"fact": fact, "category": category}


def _forget(m: re.Match[str], text: str) -> Args | None:
    q = _g(m, "q")
    if not q:
        return None
    verb = re.match(r"^i\s+(\w+)\b", q, flags=re.I)
    if verb:  # "I like coffee" -> "User likes coffee", the way casual facts are stored
        word = verb.group(1).lower()
        q = f"User {_VERB_3RD.get(word, word)}{q[verb.end() :]}"
    return {"query": q}


_PLACE = re.compile(
    r"\b(?:in|at|for)\s+(?P<place>[a-z][a-z\s./'_-]{1,40}?)\s*(?:right now|now)?[?.!]*$", re.I
)


def _time(m: re.Match[str], text: str) -> Args:
    pm = _PLACE.search(text)
    if not pm:
        return {}
    place = pm.group("place").strip()
    if place.lower() in {"the morning", "the evening", "the afternoon", "the world", "general"}:
        return {}
    return {"timezone": place}


_NUM_WORDS = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6}


def _dice(m: re.Match[str], text: str) -> Args:
    n_raw = (m.group("n") or "1").lower()
    count = int(n_raw) if n_raw.isdigit() else _NUM_WORDS.get(n_raw, 1)
    sides = int(m.group("sides")) if m.group("sides") else 6
    return {"count": max(1, min(count, 20)), "sides": max(2, min(sides, 1000))}


_TEXT_FILE = r"[\w./-]+\.(?:txt|md|py|json|csv|log|ya?ml|toml|html?|css|js|ts|ini|cfg|sh|xml)"


def _url(m: re.Match[str], text: str) -> Args | None:
    target = _g(m, "target").lower()
    if not target:
        return None
    if "." not in target:
        target = target.replace(" ", "") + ".com"
    return {"url": target}


INTENTS: list[Intent] = [
    Intent(
        "write_file",
        "write_file",
        _p(
            r"^(?:please\s+)?(?P<verb>write|save|put|add|append)\s+(?P<body>.+?)\s+(?:to|into|in)\s+"
            r"(?:the\s+)?(?:file\s+)?(?P<path>" + _TEXT_FILE + r")$"
        ),
        lambda m, t: {
            "path": _g(m, "path"),
            "content": _g(m, "body") + "\n",
            "append": m.group("verb").lower() in {"add", "append"},
        },
    ),
    # creative / open-ended writing is never a tool call, even if it mentions "rain" or "time"
    Intent(
        "open_ended",
        None,
        _p(
            r"^(?:please\s+)?(?:write|compose|draft|summari[sz]e|explain|translate)\b(?!.*\bnote\b)"
        ),
    ),
    Intent(
        "greeting",
        None,
        _p(
            r"^(hi|hello|hey|yo|good (morning|afternoon|evening))\b[\s,!.]*"
            r"(jarvis)?[\s!.]*$"
        ),
        reply="At your service. What can I do for you?",
    ),
    Intent(
        "thanks",
        None,
        _p(r"^(thanks|thank you|cheers|nice|great|perfect)\b"),
        reply="Always a pleasure.",
    ),
    Intent(
        "identity",
        None,
        _p(r"\bwho are you\b", r"\bwhat are you\b", r"\byour name\b", r"what can you do"),
        reply="I'm JARVIS, your personal assistant. I can check the time, weather and your "
        "system, do maths, remember things about you, set reminders and routines, "
        "manage files in my workspace, search the web, and, with the online brain connected, "
        "plan multi-step tasks and build code.",
    ),
    Intent(
        "routine",
        "create_routine",
        _p(
            r"^(?:please\s+)?(?P<when>every\s+[\w\s:]+?)\s*,?\s*(?:jarvis\s*,?\s*)?"
            r"(?P<what>(brief|tell|give|check|summari[sz]e|read)\b.+)$"
        ),
        lambda m, t: {"instruction": _g(m, "what"), "when": _g(m, "when")},
    ),
    Intent(
        "list_reminders",
        "list_reminders",
        _p(r"\b(list|show|what|any|check)\b.*\breminders\b", r"\bmy reminders\b"),
    ),
    Intent(
        "cancel_reminder",
        "cancel_reminder",
        _p(r"\b(cancel|delete|remove)\b.*\breminder\s*#?(?P<id>\d+)"),
        lambda m, t: {"reminder_id": int(m.group("id"))},
    ),
    Intent(
        "delete_path",
        "delete_path",
        _p(
            r"^(?:please\s+)?(?:delete|remove|erase|trash)\s+(?:the\s+)?(?:file\s+)?(?P<path>"
            + _TEXT_FILE
            + r")$",
            r"^(?:please\s+)?(?:delete|remove|erase|trash)\s+(?:the\s+)?(?:folder|directory)\s+"
            r"(?P<path>[\w./-]+)$",
        ),
        lambda m, t: {"path": _g(m, "path")},
    ),
    Intent(
        "reminder",
        "set_reminder",
        _p(
            r"remind me (?P<when>(in|at|tomorrow|tonight|every|on)\b.+?)\s+(?P<what>(to|that|about)\b.+)$",
            r"remind me (?P<what>(to|that|about)?\s*.+?)\s+(?P<when>(in|at|tomorrow|tonight|every|on)\b.+)$",
            r"set (a |an )?(reminder|alarm|timer) (for|in) (?P<when>.+?)(?: to (?P<what>.+))?$",
            r"^(?P<when>(?:every|in|at|tomorrow|tonight|on)\b.+?)\s*,?\s*remind me\s+(?P<what>(to|that|about)\b.+)$",
        ),
        lambda m, t: (
            _reminder(m, t)
            or (
                {"text": "Timer done", "when": "in " + _g(m, "when")}
                if _g(m, "when") and not _g(m, "what")
                else None
            )
        ),
    ),
    Intent(
        "reminder_needs_time",
        None,
        _p(r"^(?:please\s+)?(?:remind me|set (?:a |an )?reminder)\b"),
        reply="Sure. When should I remind you? Say it with a time, like "
        "\u201cremind me in 30 minutes to stretch\u201d or \u201cremind me at 6pm to call mum\u201d.",
    ),
    Intent(
        "forget",
        "forget",
        _p(r"^(please\s+)?forget (about |that )?(?P<q>.+)$"),
        _forget,
    ),
    Intent(
        "remember",
        "remember",
        _p(r"^(please\s+)?remember (that )?(?P<fact>.+)$", r"^note that (?P<fact>.+)$"),
        _remember,
    ),
    Intent(
        "self_fact",
        "remember",
        _p(r"^my (?P<thing>[\w\s']{2,30}?) (is|are) (?P<value>.+)$"),
        _self_fact,
    ),
    Intent(
        "self_fact",
        "remember",
        _p(
            r"^i (?:really |absolutely |totally )?(?P<verb>like|love|prefer|hate|enjoy|dislike) "
            r"(?P<what>[^?]{2,80})$",
            r"^i (?P<verb>live|work|study) (?P<what>(?:in|at|as|for) [^?]{2,60})$",
            r"^i(?:'m| am) (?P<what>(?:a|an) [\w\s-]{2,40}|vegetarian|vegan|pescatarian|"
            r"allergic to [^?]{2,40}|from [^?]{2,40}|married|single|left-handed|right-handed|"
            r"\d{1,3} years old)$",
            r"^i (?P<have>have) (?P<what>(?:a|an) [\w\s-]{2,30} (?:named|called) \w[\w\s-]{0,30})$",
        ),
        _casual_fact,
    ),
    Intent(
        "recall_all",
        "recall",
        _p(
            r"\bwhat (?:do|else do) you (?:know|remember) about me\b",
            r"\bwhat have you (?:learned|remembered) about me\b",
            r"\btell me (?:what you know )?about (?:me|myself)\b",
        ),
        lambda m, t: {"query": "user", "limit": 10},
    ),
    Intent(
        "recall",
        "recall",
        _p(
            r"what('?s| is| are) my (?P<q>.+)",
            r"do you (remember|know) (?P<q>.+)",
            r"what do you know about (?P<q>.+)",
            r"who is my (?P<q>.+)",
            r"when is my (?P<q>.+)",
            r"^(?:do|did|am|have) i (?P<q>.+)",
        ),
        lambda m, t: {"query": _g(m, "q")},
    ),
    Intent(
        "time",
        "get_time",
        _p(
            r"\bwhat('?s| is) the time\b",
            r"\bwhat time is it\b",
            r"\b(current )?time\b(?! to)",
            r"\bwhat('?s| is) (the )?(date|day)\b",
            r"\bwhat (day|date) is it\b",
            r"\btoday'?s date\b",
        ),
        _time,
    ),
    Intent(
        "weather",
        "weather",
        _p(
            r"\b(weather|temperature|forecast|raining|rain|sunny|cold|hot)\b(?: (?:in|at|for) "
            r"(?P<city>[a-z][a-z\s.'-]+))?",
        ),
        _weather,
    ),
    Intent(
        "convert",
        "convert_units",
        _p(
            r"(?:convert\s+)?(?P<value>-?[\d.]+)\s*(?P<src>[a-z]+)\s+(?:to|in|into)\s+(?P<dst>[a-z]+)\b",
            r"how many (?P<dst>[a-z]+) (?:is|are|in) (?P<value>-?[\d.]+)\s*(?P<src>[a-z]+)\b",
        ),
        _convert,
    ),
    Intent(
        "calculate",
        "calculate",
        _p(
            r"\d\s*[-+*/^x×÷]\s*\d",
            r"\d\s*%\s*of\b",
            r"\b(calculate|compute|square root|"
            r"percent of|plus|minus|times|divided by|power of|squared|cubed)\b",
        ),
        _calc,
    ),
    Intent(
        "top_processes",
        "top_processes",
        _p(
            r"\b(top|heaviest|biggest)\b.*\bprocess(es)?\b",
            r"what('?s| is) (using|eating|hogging) (the most |all |so much )?(of )?(my |the )?"
            r"(ram|memory|cpu)",
            r"\bprocess(es)?\b.*\b(using|eating|hogging)\b",
        ),
        lambda m, t: {"sort_by": "cpu"} if re.search(r"\bcpu\b", t, re.I) else {},
    ),
    Intent(
        "system",
        "system_status",
        _p(
            r"\b(system|cpu|ram|memory usage|battery|disk|"
            r"computer|pc|laptop)\b.*\b(status|usage|doing|"
            r"health|level|stats|space)?\b",
            r"\bhow('?s| is) (my|the) (computer|system|pc|laptop)\b",
        ),
    ),
    Intent("list_files", "list_files", _p(r"\b(list|show)\b.*\b(files|workspace|folder)\b")),
    Intent(
        "read_file",
        "read_file",
        _p(r"\b(read|open|show)\b (the )?file (?P<path>[\w./-]+)"),
        lambda m, t: {"path": _g(m, "path")},
    ),
    Intent(
        "write_note",
        "write_file",
        _p(r"^(?:write|save|take) (?:a )?note[: ]+(?P<body>.+)$"),
        lambda m, t: {"path": "notes.md", "content": f"- {_g(m, 'body')}\n", "append": True},
    ),
    Intent(
        "read_file_ext",
        "read_file",
        _p(
            r"^(?:please\s+)?(?:read|show|open|cat|display)(?: me)?\s+(?:the\s+)?(?:file\s+)?"
            r"(?P<path>" + _TEXT_FILE + r")$"
        ),
        lambda m, t: {"path": _g(m, "path")},
    ),
    Intent(
        "search_files",
        "search_files",
        _p(
            r"^(?:find|search|look for|show)(?: me)? (?:all |the |any )?(?:my )?(?:files|documents|notes)"
            r"(?: in (?:my |the )?workspace)? (?:containing|with|mentioning|that mention|that contain|"
            r"about|named|called) (?P<q>.+)$",
            r"^search (?:in )?(?:my |the )?(?:files|workspace|notes) for (?P<q>.+)$",
            r"^which (?:files|notes|documents) (?:mention|contain|have) (?P<q>.+)$",
        ),
        lambda m, t: {"query": _g(m, "q")},
    ),
    Intent(
        "dice",
        "roll_dice",
        _p(
            r"\broll (?:me )?(?:(?P<n>a|an|one|two|three|four|five|six|\d{1,2})\s*)?"
            r"(?:(?:dice|die)\b|d(?P<sides>\d{1,4})\b)",
            r"\b(?:flip|throw) (?:(?P<n>a|an|one|two|three|\d{1,2}) )?(?:dice|die)(?P<sides>)",
        ),
        _dice,
    ),
    Intent(
        "open_url",
        "open_url",
        _p(
            r"^(?:open|go to|launch|visit)\s+(?P<target>(?:https?://)?"
            r"[\w-]+\.[\w./?=&%-]+)$",
            r"^(?:open|go to|visit)\s+(?P<target>youtube|google|github|"
            r"gmail|reddit|twitter|wikipedia|netflix|spotify web)$",
        ),
        _url,
    ),
    Intent(
        "run_command",
        "run_command",
        _p(
            r"^(?:run|execute)\s+(?:the\s+)?(?:command\s+)?(?P<cmd>(?:ls|pwd|echo|cat|head|tail|wc|"
            r"grep|find|date|whoami|uname|df|du|git|pytest)\b.*)$"
        ),
        lambda m, t: {"command": _g(m, "cmd")},
    ),
    Intent(
        "open_app",
        "open_app",
        _p(
            r"^(?:open|launch|start|run)\s+(?:the\s+)?(?P<name>[\w .+-]+?)"
            r"(?:\s+app)?$"
        ),
        lambda m, t: {"name": _g(m, "name")},
    ),
    Intent(
        "wikipedia",
        "wikipedia",
        _p(
            r"^(?:who|what) (?:is|was|are|were) (?:an? |the )?"
            r"(?P<topic>[^?]{2,60})\??$",
            r"^tell me about (?P<topic>.+)$",
        ),
        lambda m, t: {"topic": _g(m, "topic")},
    ),
    Intent(
        "search",
        "web_search",
        _p(
            r"^(?:search|google|look up|find)(?: the web)?(?: for)? "
            r"(?P<q>.+)$"
        ),
        lambda m, t: {"query": _g(m, "q")},
    ),
]

_SPLIT = re.compile(r"\s*(?:,\s*and then|,\s*then|\band then\b|\balso\b|;|\band\b)\s*", re.I)
_WAKE = re.compile(r"^(?:hey |ok |okay )?jarvis[\s,!.]+", re.I)


def route_one(text: str) -> Route:
    text = _WAKE.sub("", text.strip()).strip()
    for intent in INTENTS:
        for pattern in intent.patterns:
            m = pattern.search(text)
            if not m:
                continue
            if intent.tool is None:
                return Route(None, reply=intent.reply, intent=intent.name, text=text)
            args = intent.build(m, text)
            if args is None:
                continue
            return Route(intent.tool, args, intent=intent.name, text=text)
    return Route(None, intent="unknown", text=text)


def route(text: str) -> list[Route]:
    """Route a whole utterance; compound requests yield several routes."""
    whole = route_one(text)
    parts = [p for p in _SPLIT.split(_WAKE.sub("", text)) if p and len(p.split()) >= 2]
    if len(parts) < 2:
        return [whole]
    routes = [route_one(p) for p in parts]
    known = [r.intent not in {"unknown", "open_ended"} for r in routes]
    if all(known):
        return routes
    # Intents with free-text payloads ("remind me to buy bread and milk") keep the "and";
    # otherwise answer the parts we understand and say which part needs the online brain.
    if any(known) and whole.intent == "unknown":
        return routes
    return [whole]
