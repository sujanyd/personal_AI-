"""GeminiLLM against a fake Gemini REST API (SSE over httpx.MockTransport)."""

import json

import httpx
import pytest

from jarvis.app import create_jarvis
from jarvis.brain.gemini import GeminiLLM, to_contents, to_tools
from jarvis.brain.llm import ClaudeLLM, LLMError, make_llm
from jarvis.config import Settings


def sse(*chunks: dict) -> bytes:
    return b"".join(f"data: {json.dumps(c)}\r\n\r\n".encode() for c in chunks)


def chunk(parts, finish=None, usage=None):
    cand = {"content": {"role": "model", "parts": parts}}
    if finish:
        cand["finishReason"] = finish
    out = {"candidates": [cand]}
    if usage:
        out["usageMetadata"] = usage
    return out


def make(handler, **overrides):
    overrides.setdefault("fallback_models", [])
    settings = Settings(google_api_key="g-test", **overrides)
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    llm = GeminiLLM(settings, client=client)
    llm.max_retries = 1
    return llm


TOOLS = [
    {
        "name": "weather",
        "description": "Weather [risk: safe]",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "additionalProperties": False,
        },
        "eager_input_streaming": True,
    }
]


async def test_turn_streams_text_thoughts_and_tool_call():
    seen = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen["url"] = str(request.url)
        seen["key"] = request.headers.get("x-goog-api-key")
        seen["body"] = json.loads(request.content)
        body = sse(
            chunk([{"text": "Weighing it up", "thought": True}]),
            chunk([{"text": "Checking "}]),
            chunk([{"text": "now."}]),
            chunk(
                [
                    {
                        "functionCall": {"id": "c1", "name": "weather", "args": {"city": "Paris"}},
                        "thoughtSignature": "SIG_A",
                    }
                ],
                finish="STOP",
                usage={
                    "promptTokenCount": 60,
                    "candidatesTokenCount": 30,
                    "thoughtsTokenCount": 12,
                },
            ),
        )
        return httpx.Response(200, content=body, headers={"content-type": "text/event-stream"})

    llm = make(handler)
    texts, thoughts = [], []
    turn = await llm.turn(
        "be brief",
        [{"role": "user", "content": "weather in paris?"}],
        TOOLS,
        texts.append,
        thoughts.append,
    )

    assert "models/gemini-3.5-flash-lite:streamGenerateContent" in seen["url"]
    assert "alt=sse" in seen["url"]
    assert seen["key"] == "g-test"
    body = seen["body"]
    assert body["systemInstruction"]["parts"][0]["text"] == "be brief"
    assert body["contents"] == [{"role": "user", "parts": [{"text": "weather in paris?"}]}]
    decl = body["tools"][0]["functionDeclarations"][0]
    assert decl["name"] == "weather" and decl["parametersJsonSchema"]["properties"]["city"]
    assert body["generationConfig"]["thinkingConfig"]["includeThoughts"] is True

    assert texts == ["Checking ", "now."]
    assert thoughts == ["Weighing it up"]
    assert turn.text == "Checking now."
    assert turn.stop_reason == "tool_use"
    assert turn.tool_calls == [("c1", "weather", {"city": "Paris"})]
    assert turn.input_tokens == 60 and turn.output_tokens == 42
    tool_block = [b for b in turn.content if b["type"] == "tool_use"][0]
    assert tool_block["signature"] == "SIG_A"


def test_round_trip_keeps_signatures_and_pairs_results():
    messages = [
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
        {
            "role": "user",
            "content": [
                {
                    "type": "image",
                    "source": {"type": "base64", "media_type": "image/png", "data": "AA=="},
                },
                {"type": "text", "text": "two cities"},
            ],
        },
        {
            "role": "assistant",
            "content": [
                {"type": "text", "text": "On it."},
                {
                    "type": "tool_use",
                    "id": "a",
                    "name": "weather",
                    "input": {"city": "X"},
                    "signature": "S",
                },
                {"type": "tool_use", "id": "b", "name": "time", "input": {}},
            ],
        },
        {
            "role": "user",
            "content": [
                {"type": "tool_result", "tool_use_id": "a", "content": "sunny", "is_error": False},
                {"type": "tool_result", "tool_use_id": "b", "content": "boom", "is_error": True},
            ],
        },
    ]
    contents = to_contents(messages)
    assert [c["role"] for c in contents] == ["user", "model", "user", "model", "user"]
    assert contents[2]["parts"][0] == {"inlineData": {"mimeType": "image/png", "data": "AA=="}}
    model_parts = contents[3]["parts"]
    assert model_parts[1]["thoughtSignature"] == "S"
    assert "thoughtSignature" not in model_parts[2]
    assert contents[4]["parts"] == [
        {"functionResponse": {"id": "a", "name": "weather", "response": {"result": "sunny"}}},
        {"functionResponse": {"id": "b", "name": "time", "response": {"error": "boom"}}},
    ]


def test_consecutive_same_role_messages_are_merged():
    contents = to_contents([{"role": "user", "content": "a"}, {"role": "user", "content": "b"}])
    assert contents == [{"role": "user", "parts": [{"text": "a"}, {"text": "b"}]}]


def test_to_tools_empty():
    assert to_tools([]) == []


@pytest.mark.parametrize(
    ("finish", "expected"),
    [("SAFETY", "refusal"), ("MAX_TOKENS", "max_tokens"), ("STOP", "end_turn")],
)
async def test_finish_reasons(finish, expected):
    def handler(request):
        return httpx.Response(200, content=sse(chunk([{"text": "x"}], finish=finish)))

    turn = await make(handler).turn("s", [{"role": "user", "content": "q"}], [])
    assert turn.stop_reason == expected


async def test_prompt_block_is_refusal():
    def handler(request):
        return httpx.Response(200, content=sse({"promptFeedback": {"blockReason": "SAFETY"}}))

    turn = await make(handler).turn("s", [{"role": "user", "content": "q"}], [])
    assert turn.stop_reason == "refusal"


async def test_missing_call_id_gets_one():
    def handler(request):
        part = {"functionCall": {"name": "weather", "args": {}}}
        return httpx.Response(200, content=sse(chunk([part], finish="STOP")))

    turn = await make(handler).turn("s", [{"role": "user", "content": "q"}], TOOLS)
    assert turn.tool_calls[0][0].startswith("call_")


@pytest.mark.parametrize(
    ("status", "body", "recoverable", "needle"),
    [
        (400, '{"error":{"message":"API key not valid"}}', True, "API key"),
        (403, "{}", True, "API key"),
        (429, "{}", True, "rate limit"),
        (503, "{}", True, "503"),
        (400, '{"error":{"message":"bad schema"}}', False, "bad schema"),
        (404, "{}", False, "not found"),
    ],
)
async def test_http_errors(status, body, recoverable, needle):
    calls = []

    def handler(request):
        calls.append(1)
        return httpx.Response(status, content=body.encode())

    with pytest.raises(LLMError) as info:
        await make(handler).turn("s", [{"role": "user", "content": "q"}], [])
    assert info.value.recoverable is recoverable
    assert needle in str(info.value)
    if status in (429, 503):
        assert len(calls) == 2  # retried once


async def test_retry_then_success():
    calls = []

    def handler(request):
        calls.append(1)
        if len(calls) == 1:
            return httpx.Response(503)
        return httpx.Response(200, content=sse(chunk([{"text": "ok"}], finish="STOP")))

    turn = await make(handler).turn("s", [{"role": "user", "content": "q"}], [])
    assert turn.text == "ok" and len(calls) == 2


async def test_network_error_is_recoverable():
    def handler(request):
        raise httpx.ConnectError("down")

    with pytest.raises(LLMError) as info:
        await make(handler).turn("s", [{"role": "user", "content": "q"}], [])
    assert info.value.recoverable


async def test_malformed_function_call():
    def handler(request):
        return httpx.Response(200, content=sse(chunk([], finish="MALFORMED_FUNCTION_CALL")))

    with pytest.raises(LLMError):
        await make(handler).turn("s", [{"role": "user", "content": "q"}], TOOLS)


async def test_complete_json():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["body"] = json.loads(request.content)
        return httpx.Response(200, json=chunk([{"text": '{"files": []}'}], finish="STOP"))

    data = await make(handler).complete_json("sys", "make it", {"type": "object"})
    assert data == {"files": []}
    assert seen["url"].endswith(":generateContent")
    assert seen["body"]["generationConfig"]["responseMimeType"] == "application/json"
    assert seen["body"]["generationConfig"]["responseJsonSchema"] == {"type": "object"}


async def test_complete_json_errors():
    def bad_json(request):
        return httpx.Response(200, json=chunk([{"text": "nope"}], finish="STOP"))

    def refused(request):
        return httpx.Response(200, json=chunk([], finish="SAFETY"))

    def http_err(request):
        return httpx.Response(500)

    for handler in (bad_json, refused, http_err):
        with pytest.raises(LLMError) as info:
            await make(handler).complete_json("s", "p", {"type": "object"})
        assert not info.value.recoverable


def test_provider_selection_and_defaults(tmp_path):
    g = Settings(google_api_key="k", anthropic_api_key=None)
    assert g.provider == "gemini" and g.model == "gemini-3.5-flash-lite" and g.online
    assert isinstance(make_llm(g), GeminiLLM)

    c = Settings(provider="Claude", anthropic_api_key="k", google_api_key=None)
    assert c.provider == "claude" and c.model == "claude-opus-5-5" and c.online
    assert isinstance(make_llm(c), ClaudeLLM)

    assert not Settings(google_api_key=None, anthropic_api_key="k").online
    assert Settings(google_api_key="k", model="gemini-4-neon").model == "gemini-4-neon"
    with pytest.raises(ValueError):
        Settings(provider="nope")


def test_create_jarvis_goes_online_with_google_key(settings, memory):
    settings.google_api_key = "k"
    j = create_jarvis(settings, memory=memory)
    assert j.agent.mode == "online" and isinstance(j.agent.llm, GeminiLLM)


async def test_busy_model_falls_back_at_once_with_skip_signatures():
    seen = []

    def handler(request):
        model = str(request.url).split("/models/")[1].split(":")[0]
        body = json.loads(request.content)
        sigs = [
            p.get("thoughtSignature")
            for c in body["contents"]
            for p in c["parts"]
            if "thoughtSignature" in p
        ]
        seen.append((model, sigs))
        if model == "main-model":
            return httpx.Response(503, json={"error": {"message": "high demand"}})
        return httpx.Response(200, content=sse(chunk([{"text": "ok"}], finish="STOP")))

    llm = make(handler, model="main-model", fallback_models=["spare-model"])
    history = [
        {"role": "user", "content": "q"},
        {
            "role": "assistant",
            "content": [
                {"type": "tool_use", "id": "a", "name": "weather", "input": {}, "signature": "REAL"}
            ],
        },
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "a", "content": "x"}]},
    ]
    turn = await llm.turn("s", history, TOOLS)
    assert turn.text == "ok"
    assert seen == [("main-model", ["REAL"]), ("spare-model", ["skip_thought_signature_validator"])]


def test_default_plan_has_fallbacks():
    llm = GeminiLLM(Settings(google_api_key="k"))
    assert llm._plan()[0] == "gemini-3.5-flash-lite"
    assert "gemini-helium" in llm._plan()


async def test_busy_model_is_skipped_for_a_while():
    calls = []

    def handler(request):
        model = str(request.url).split("/models/")[1].split(":")[0]
        calls.append(model)
        if model == "main-model":
            return httpx.Response(503)
        return httpx.Response(200, content=sse(chunk([{"text": "ok"}], finish="STOP")))

    llm = make(handler, model="main-model", fallback_models=["spare-model"])
    await llm.turn("s", [{"role": "user", "content": "q"}], [])
    await llm.turn("s", [{"role": "user", "content": "q"}], [])
    assert calls == ["main-model", "spare-model", "spare-model"]
