"""Long-term memory tools the model can call explicitly."""

from __future__ import annotations

import time

from pydantic import BaseModel, Field

from jarvis.tools.base import ToolContext, ToolResult, tool


class RememberArgs(BaseModel):
    fact: str = Field(
        min_length=3,
        max_length=500,
        description="A self-contained fact, e.g. 'User's sister is called Ayesha'",
    )
    category: str = Field("general", description="preference | person | project | general")


@tool("remember", "Save a durable fact about the user to long-term memory", tags=("memory",))
async def remember(args: RememberArgs, ctx: ToolContext) -> ToolResult:
    fact, created = ctx.memory.remember(args.fact, args.category, source="tool")
    ctx.bus.emit("memory.saved", session_id=ctx.session_id, **fact.to_dict())
    verb = "Saved" if created else "Updated"
    return ToolResult.success(f"{verb} memory #{fact.id}: {fact.text}", id=fact.id, created=created)


class RecallArgs(BaseModel):
    query: str = Field(
        min_length=1, description="What to look for; 'user' or 'everything' lists all facts"
    )
    limit: int = Field(5, ge=1, le=20)


_EVERYTHING = {"user", "me", "myself", "everything", "all", "*"}


@tool("recall", "Search long-term memory for facts relevant to a query", tags=("memory",))
async def recall(args: RecallArgs, ctx: ToolContext) -> ToolResult:
    if args.query.strip().lower() in _EVERYTHING:  # "what do you know about me"
        facts = ctx.memory.list_facts(limit=args.limit)
    else:
        facts = ctx.memory.recall(args.query, k=args.limit)
    if not facts:
        return ToolResult.success("Nothing relevant in memory.", facts=[])
    return ToolResult.success(
        "\n".join(f"#{f.id} {f.text}" for f in facts), facts=[f.to_dict() for f in facts]
    )


class ForgetArgs(BaseModel):
    fact_id: int | None = Field(None, description="Exact memory id, if known")
    query: str | None = Field(None, description="Otherwise, describe the memory to forget")


@tool("forget", "Delete a memory by id or by description", tags=("memory",))
async def forget(args: ForgetArgs, ctx: ToolContext) -> ToolResult:
    if args.fact_id is not None:
        ok = ctx.memory.forget(args.fact_id)
        return (
            ToolResult.success(f"Forgot memory #{args.fact_id}")
            if ok
            else ToolResult.error(f"No memory #{args.fact_id}")
        )
    if args.query:
        removed = ctx.memory.forget_matching(args.query)
        if removed:
            return ToolResult.success(f"Forgot: {removed[0].text}")
        return ToolResult.error(f"Nothing in memory matches {args.query!r}")
    return ToolResult.error("Give a fact_id or a query")


class SearchConversationsArgs(BaseModel):
    query: str = Field(min_length=2, description="Words to look for, e.g. 'film recommendation'")
    limit: int = Field(6, ge=1, le=20)


@tool(
    "search_conversations",
    "Search every past conversation with the user, including ones from earlier days",
    tags=("memory",),
)
async def search_conversations(args: SearchConversationsArgs, ctx: ToolContext) -> ToolResult:
    hits = ctx.memory.search_messages(args.query, limit=args.limit)
    if not hits:
        return ToolResult.success("No past conversation mentions that.", messages=[])
    hits.sort(key=lambda m: m["created_at"])
    lines = [
        f"[{time.strftime('%Y-%m-%d %H:%M', time.localtime(m['created_at']))}] "
        f"{'User' if m['role'] == 'user' else 'Jarvis'}: {m['content'][:400]}"
        for m in hits
    ]
    return ToolResult.success("\n".join(lines), messages=hits)
