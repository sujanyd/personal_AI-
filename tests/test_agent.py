import asyncio

from conftest import FakeLLM, text_turn, tool_turn

from jarvis.brain.llm import LLMError
from jarvis.config import ApprovalMode


async def collect(bus):
    events = []

    async def _run(q):
        while True:
            events.append(await q.get())

    return events, _run


async def test_offline_answers_with_tools_and_traces(make_agent, memory):
    agent = make_agent()
    r = await agent.run("what's 6 times 7 and what time is it")
    assert r.mode == "offline" and [c.name for c in r.tool_calls] == ["calculate", "get_time"]
    assert r.text.startswith("That's 42.")
    assert memory.run_detail(r.run_id)["status"] == "ok"
    assert len(memory.run_detail(r.run_id)["tool_calls"]) == 2
    unknown = await agent.run("compose a sonnet about rust")
    assert "GOOGLE_API_KEY" in unknown.text and not unknown.tool_calls


async def test_offline_memory_roundtrip(make_agent):
    agent = make_agent()
    await agent.run("my dog's name is Biscuit")
    r = await agent.run("what's my dog's name")
    assert "Biscuit" in r.text


async def test_online_tool_loop(make_agent, memory):
    llm = FakeLLM(
        [
            tool_turn(
                ("calculate", {"expression": "1337*3"}), ("get_time", {}), text="Let me check."
            ),
            text_turn("4011, and it's teatime."),
        ]
    )
    agent = make_agent(llm)
    memory.remember("User's name is Sujan")
    r = await agent.run("what's 1337 times 3, and the time? and remind me of my name")
    assert r.mode == "online" and r.steps == 2
    assert r.text == "Let me check. 4011, and it's teatime."
    assert [c.name for c in r.tool_calls] == ["calculate", "get_time"]
    assert r.input_tokens == 220 and r.output_tokens == 50
    # second request carried both tool results back in ONE user message
    results = llm.calls[1][-1]["content"]
    assert [b["type"] for b in results] == ["tool_result", "tool_result"]
    assert results[0]["content"] == "1337*3 = 4011" and results[0]["is_error"] is False
    # relevant memory was injected into the user turn, not the (cached) system prompt
    first_user = llm.calls[0][-1]["content"][-1]["text"]
    assert "Sujan" in first_user and "Sujan" not in llm.systems[0]
    assert all(t.get("eager_input_streaming") for t in llm.tools_seen[0])


async def test_history_is_replayed(make_agent):
    llm = FakeLLM([text_turn("Hello!"), text_turn("You said hi.")])
    agent = make_agent(llm)
    await agent.run("hi", "s1")
    await agent.run("what did I say?", "s1")
    roles = [m["role"] for m in llm.calls[1]]
    assert roles == ["user", "assistant", "user"]
    assert llm.calls[1][0]["content"] == "hi"


async def test_tool_errors_are_reported_to_the_model(make_agent):
    llm = FakeLLM(
        [
            tool_turn(("no_such_tool", {})),
            tool_turn(("calculate", {"expression": 5})),
            text_turn("Sorry about that."),
        ]
    )
    r = await make_agent(llm).run("break things")
    assert [c.ok for c in r.tool_calls] == [False, False]
    assert llm.calls[1][-1]["content"][0]["is_error"] is True
    assert "Invalid arguments" in llm.calls[2][-1]["content"][0]["content"]


async def test_denied_tool_is_not_executed(make_agent, bus, settings):
    llm = FakeLLM(
        [
            tool_turn(("write_file", {"path": "x.txt", "content": "hi"})),
            text_turn("Understood, I won't."),
        ]
    )
    agent = make_agent(llm, ApprovalMode.ASK)

    async def deny_all():
        async with bus.subscribe() as q:
            while True:
                ev = await q.get()
                if ev.type == "approval.requested":
                    agent.gate.resolve(ev.data["id"], approved=False)

    denier = asyncio.create_task(deny_all())
    await asyncio.sleep(0)
    r = await agent.run("write x.txt")
    denier.cancel()
    assert r.tool_calls[0].decision == "denied" and not r.tool_calls[0].ok
    assert not (settings.workspace_dir / "x.txt").exists()
    assert "declined" in llm.calls[1][-1]["content"][0]["content"]


async def test_recoverable_llm_error_falls_back_offline(make_agent):
    llm = FakeLLM([LLMError("Can't reach Claude (network)", recoverable=True)])
    r = await make_agent(llm).run("what's 2+2")
    assert r.mode == "offline-fallback" and r.text == "That's 4."


async def test_fatal_llm_error_fails_run_cleanly(make_agent, memory):
    llm = FakeLLM([LLMError("bad request", recoverable=False)])
    r = await make_agent(llm).run("hello")
    assert r.error and "bad request" in r.error
    assert memory.run_detail(r.run_id)["status"] == "failed"


async def test_step_limit_and_refusal(make_agent, settings):
    settings.max_agent_steps = 2
    looping = FakeLLM([tool_turn(("get_time", {})), tool_turn(("get_time", {}))])
    r = await make_agent(looping).run("loop forever")
    assert r.steps == 2 and "step limit" in r.text
    refused = FakeLLM([text_turn("", stop="refusal")])
    assert (await make_agent(refused).run("something bad")).text == "I can't help with that one."


async def test_images_are_sent_as_blocks(make_agent):
    llm = FakeLLM([text_turn("A terminal with a stack trace.")])
    await make_agent(llm).run(
        "what's on my screen?", images=[{"media_type": "image/png", "data": "iVBORw0KGgo="}]
    )
    blocks = llm.calls[0][-1]["content"]
    assert blocks[0]["type"] == "image" and blocks[0]["source"]["media_type"] == "image/png"


async def test_events_stream_in_order(make_agent, bus):
    llm = FakeLLM([tool_turn(("get_time", {})), text_turn("Noon.")])
    agent = make_agent(llm)
    async with bus.subscribe() as q:
        await agent.run("time?")
        types = []
        while not q.empty():
            types.append(q.get_nowait().type)
    assert types[0] == "run.started" and types[-1] == "run.finished"
    assert types.index("tool.started") < types.index("tool.finished")
    assert "thinking" in types and "text.delta" in types


async def test_concurrent_sessions_and_serialised_session(make_agent):
    agent = make_agent()
    results = await asyncio.gather(*(agent.run("what's 2+2", f"s{i}") for i in range(10)))
    assert all(r.text == "That's 4." for r in results)
