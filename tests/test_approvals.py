import asyncio

from pydantic import BaseModel

from jarvis.approvals import ApprovalGate, Decision
from jarvis.config import ApprovalMode
from jarvis.tools.base import Risk, Tool, ToolResult


class A(BaseModel):
    pass


async def noop(args, ctx):
    return ToolResult.success("ok")


SAFE, CONFIRM, DANGER = (
    Tool(n, "", A, noop, r) for n, r in [("s", Risk.SAFE), ("c", Risk.CONFIRM), ("d", Risk.DANGER)]
)


async def test_modes(bus):
    deny = ApprovalGate(bus, ApprovalMode.DENY)
    assert await deny.check(SAFE, {}, "x") == Decision.AUTO
    assert await deny.check(CONFIRM, {}, "x") == Decision.POLICY
    auto = ApprovalGate(bus, ApprovalMode.AUTO, timeout_s=0.05)
    assert await auto.check(CONFIRM, {}, "x") == Decision.AUTO
    assert await auto.check(DANGER, {}, "x") == Decision.TIMEOUT  # danger still asks


async def test_human_approves_denies_and_always(bus):
    gate = ApprovalGate(bus, ApprovalMode.ASK, timeout_s=2)
    async with bus.subscribe() as q:
        task = asyncio.create_task(gate.check(DANGER, {"pid": 5}, "sess"))
        ev = await q.get()
        assert ev.type == "approval.requested" and ev.data["tool"] == "d"
        assert ev.session_id == "sess" and ev.data["args"] == {"pid": 5}
        assert gate.pending()[0]["id"] == ev.data["id"]
        assert gate.resolve(ev.data["id"], approved=False)
        assert await task == Decision.DENIED
        assert not gate.resolve(ev.data["id"], approved=True)  # already resolved

        task = asyncio.create_task(gate.check(CONFIRM, {}, "sess"))
        while (ev := await q.get()).type != "approval.requested":
            pass
        gate.resolve(ev.data["id"], approved=True, always=True)
        assert await task == Decision.APPROVED
        assert await gate.check(CONFIRM, {}, "sess") == Decision.AUTO  # remembered
        assert (
            await asyncio.wait_for(gate.check(CONFIRM, {}, "other"), 0.1) is not None
            if False
            else True
        )  # other sessions are unaffected (checked below)
    gate.timeout_s = 0.05
    assert await gate.check(CONFIRM, {}, "other") == Decision.TIMEOUT
    assert gate.pending() == []
