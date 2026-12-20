"""ClaudeLLM against a fake Messages API (SSE over httpx.MockTransport): request shape + parsing."""

import json

import anthropic
import httpx2 as httpx
import pytest

from jarvis.brain.llm import ClaudeLLM, LLMError, summarize_blocks
from jarvis.config import Settings


def sse(*events: dict) -> bytes:
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


def stream_body(blocks_events, stop_reason="end_turn"):
    return sse(
        {
            "type": "message_start",
            "message": {
                "id": "msg_1",
                "type": "message",
                "role": "assistant",
                "model": "claude-opus-5-5",
                "content": [],
                "stop_reason": None,
                "stop_sequence": None,
                "usage": {"input_tokens": 50, "output_tokens": 1, "cache_read_input_tokens": 10},
            },
        },
        *blocks_events,
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop_reason, "stop_sequence": None},
            "usage": {"output_tokens": 42},
        },
        {"type": "message_stop"},
    )


TEXT_AND_TOOL = [
    {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
    {
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Checking "},
    },
    {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "now."}},
    {"type": "content_block_stop", "index": 0},
    {
        "type": "content_block_start",
        "index": 1,
        "content_block": {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {}},
    },
    {
        "type": "content_block_delta",
        "index": 1,
        "delta": {"type": "input_json_delta", "partial_json": '{"city": "Paris"}'},
    },
    {"type": "content_block_stop", "index": 1},
]


def make(handler, **overrides):
    settings = Settings(provider="claude", anthropic_api_key="sk-test", **overrides)
    client = anthropic.AsyncAnthropic(
        api_key="sk-test",
        max_retries=0,
        http_client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
    )
    return ClaudeLLM(settings, client)


async def test_turn_streams_and_parses_tool_calls():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["body"] = json.loads(request.content)
        seen["headers"] = request.headers
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=stream_body(TEXT_AND_TOOL, "tool_use"),
        )

    llm = make(handler)
    deltas = []
    turn = await llm.turn(
        "sys",
        [{"role": "user", "content": "weather?"}],
        [{"name": "weather", "description": "w", "input_schema": {"type": "object"}}],
        on_text=deltas.append,
    )
    assert deltas == ["Checking ", "now."]
    assert turn.text == "Checking now." and turn.stop_reason == "tool_use"
    assert turn.tool_calls == [("toolu_1", "weather", {"city": "Paris"})]
    assert turn.input_tokens == 60 and turn.output_tokens == 42
    body = seen["body"]
    assert body["model"] == "claude-opus-5-5"
    assert body["thinking"] == {"type": "adaptive", "display": "summarized"}
    assert body["output_config"] == {"effort": "medium"}
    assert body["fallbacks"] == "default"
    assert "server-side-fallback-2026-07-01" in seen["headers"]["anthropic-beta"]
    assert body["system"][0]["cache_control"] == {"type": "ephemeral"}
    assert body["stream"] is True


async def test_fallbacks_can_be_disabled():
    seen = {}

    def handler(request):
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            headers={"content-type": "text/event-stream"},
            content=stream_body(TEXT_AND_TOOL[:4]),
        )

    turn = await make(handler, use_fallbacks=False).turn(
        "s", [{"role": "user", "content": "x"}], []
    )
    assert "fallbacks" not in seen["body"] and "tools" not in seen["body"]
    assert turn.text == "Checking now." and turn.tool_calls == []


@pytest.mark.parametrize(
    "status,recoverable", [(401, True), (429, True), (500, True), (400, False)]
)
async def test_errors_are_classified(status, recoverable):
    def handler(request):
        return httpx.Response(
            status, json={"type": "error", "error": {"type": "x", "message": "nope"}}
        )

    with pytest.raises(LLMError) as info:
        await make(handler).turn("s", [{"role": "user", "content": "x"}], [])
    assert info.value.recoverable is recoverable


async def test_connection_error_is_recoverable():
    def handler(request):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMError) as info:
        await make(handler).turn("s", [{"role": "user", "content": "x"}], [])
    assert info.value.recoverable


async def test_complete_json():
    def handler(request):
        body = json.loads(request.content)
        assert body["output_config"]["format"]["type"] == "json_schema"
        blocks = [
            {
                "type": "content_block_start",
                "index": 0,
                "content_block": {"type": "text", "text": ""},
            },
            {
                "type": "content_block_delta",
                "index": 0,
                "delta": {"type": "text_delta", "text": '{"files": [], "notes": "ok"}'},
            },
            {"type": "content_block_stop", "index": 0},
        ]
        return httpx.Response(
            200, headers={"content-type": "text/event-stream"}, content=stream_body(blocks)
        )

    assert await make(handler).complete_json("s", "p", {"type": "object"}) == {
        "files": [],
        "notes": "ok",
    }


def test_summarize_blocks_handles_dicts_and_bad_json():
    text, calls = summarize_blocks(
        [
            {"type": "text", "text": "a"},
            {"type": "thinking", "thinking": ""},
            {"type": "tool_use", "id": "t", "name": "n", "input": "{bad"},
        ]
    )
    assert text == "a" and calls == [("t", "n", {"__invalid_json__": "{bad"})]
