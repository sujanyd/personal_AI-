import pytest

from jarvis.brain.router import route, route_one, to_expression

CASES = [
    ("hello jarvis", "greeting", None, {}),
    ("Hey Jarvis, what time is it?", "time", "get_time", {}),
    ("what's the date today", "time", "get_time", {}),
    ("what's the weather in New York", "weather", "weather", {"city": "New York"}),
    ("is it going to rain today", "weather", "weather", {}),
    ("what's 15% of 240", "calculate", "calculate", {"expression": "(15/100*240)"}),
    ("what is 12 times 7", "calculate", "calculate", {"expression": "12 * 7"}),
    ("square root of 144", "calculate", "calculate", {"expression": "sqrt(144)"}),
    (
        "convert 5 km to miles",
        "convert",
        "convert_units",
        {"value": 5.0, "from_unit": "km", "to_unit": "miles"},
    ),
    ("100 f in c", "convert", "convert_units", {"value": 100.0, "from_unit": "f", "to_unit": "c"}),
    (
        "remind me in 10 minutes to check the oven",
        "reminder",
        "set_reminder",
        {"text": "check the oven", "when": "in 10 minutes"},
    ),
    (
        "remind me to call mum tomorrow at 6pm",
        "reminder",
        "set_reminder",
        {"text": "call mum", "when": "tomorrow at 6pm"},
    ),
    (
        "set a timer for 5 minutes",
        "reminder",
        "set_reminder",
        {"text": "Timer done", "when": "in 5 minutes"},
    ),
    (
        "every day at 8am brief me on the weather",
        "routine",
        "create_routine",
        {"instruction": "brief me on the weather", "when": "every day at 8am"},
    ),
    ("show my reminders", "list_reminders", "list_reminders", {}),
    ("cancel reminder #3", "cancel_reminder", "cancel_reminder", {"reminder_id": 3}),
    (
        "remember that I prefer window seats",
        "remember",
        "remember",
        {"fact": "User prefer window seats", "category": "preference"},
    ),
    (
        "my wife's birthday is March 3rd",
        "self_fact",
        "remember",
        {"fact": "User's wife's birthday is March 3rd", "category": "person"},
    ),
    ("what's my wife's birthday", "recall", "recall", {"query": "wife's birthday"}),
    ("forget my wife's birthday", "forget", "forget", {"query": "my wife's birthday"}),
    ("how is my computer doing", "system", "system_status", {}),
    ("what's eating my ram", "top_processes", "top_processes", {}),
    ("list my files", "list_files", "list_files", {}),
    (
        "take a note: renew passport",
        "write_note",
        "write_file",
        {"path": "notes.md", "content": "- renew passport\n", "append": True},
    ),
    ("open youtube.com", "open_url", "open_url", {"url": "youtube.com"}),
    ("open github", "open_url", "open_url", {"url": "github.com"}),
    ("launch spotify", "open_app", "open_app", {"name": "spotify"}),
    ("who was Alan Turing", "wikipedia", "wikipedia", {"topic": "Alan Turing"}),
    (
        "search for best mechanical keyboards 2026",
        "search",
        "web_search",
        {"query": "best mechanical keyboards 2026"},
    ),
    ("write me a poem about the sea", "open_ended", None, {}),
]


@pytest.mark.parametrize("text,intent,tool,args", CASES)
def test_route_one(text, intent, tool, args):
    r = route_one(text)
    assert (r.intent, r.tool) == (intent, tool)
    if args:
        assert r.args == args


def test_compound_requests_split():
    routes = route("what time is it and what's the weather in Paris")
    assert [r.tool for r in routes] == ["get_time", "weather"]
    assert routes[1].args == {"city": "Paris"}
    # "and" inside a payload is not a split point
    only = route("remind me in 5 minutes to buy bread and milk")
    assert len(only) == 1 and only[0].args["text"] == "buy bread and milk"


def test_to_expression():
    assert to_expression("what is 2 plus 2") == "2 + 2"
    assert to_expression("tell me a joke") is None


def test_partial_compound_answers_known_parts():
    routes = route("tell me a joke and what is 6 times 7")
    assert [r.tool for r in routes] == [None, "calculate"]
    assert routes[0].text == "tell me a joke"
    both = route("what's the weather in Oslo and remind me in 30 minutes to leave")
    assert [r.tool for r in both] == ["weather", "set_reminder"]


async def test_partial_compound_reply(make_agent):
    r = await make_agent().run("tell me a joke and what is 6 times 7")
    assert r.text == "I can't do “tell me a joke” without my online brain. That's 42."
