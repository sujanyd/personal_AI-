import time

from jarvis.scheduler import Scheduler


async def test_tick_fires_due_and_reschedules(memory, bus):
    now = [1_000_000.0]
    sched = Scheduler(memory, bus, clock=lambda: now[0])
    memory.add_reminder("drink water", now[0] - 5, every_s=3600)
    memory.add_reminder("one-off", now[0] - 1)
    memory.add_reminder("future", now[0] + 60)
    async with bus.subscribe() as q:
        assert await sched.tick() == 2
        fired = [q.get_nowait().data["text"] for _ in range(2)]
    assert set(fired) == {"drink water", "one-off"}
    pending = {r["text"]: r for r in memory.pending_reminders()}
    assert set(pending) == {"drink water", "future"}
    assert await sched.tick() == 0


async def test_routines_run_through_the_agent(memory, bus):
    sched = Scheduler(memory, bus)
    seen = []

    async def runner(prompt, session):
        seen.append((prompt, session))
        return "Sunny, 22°C."

    sched.routine_runner = runner
    memory.add_reminder("run: brief me on the weather", time.time() - 1, session_id="s9")
    async with bus.subscribe() as q:
        await sched.tick()
        ev = q.get_nowait()
    assert seen == [("brief me on the weather", "s9")]
    assert ev.data["result"] == "Sunny, 22°C." and ev.session_id == "s9"


async def test_background_loop_fires(memory, bus):
    sched = Scheduler(memory, bus, poll_s=0.05)
    sched.start()
    async with bus.subscribe() as q:
        memory.add_reminder("soon", time.time() + 0.1)
        sched.poke()
        import asyncio

        ev = await asyncio.wait_for(q.get(), 2)
    await sched.stop()
    assert ev.type == "reminder.fired" and sched.fired == 1
