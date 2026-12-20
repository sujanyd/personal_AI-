"""Reminders and routines, backed by the scheduler."""

from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, Field

from jarvis.scheduler import ROUTINE_PREFIX
from jarvis.timeparse import WEEKDAYS_EVERY, TimeParseError, parse_when
from jarvis.tools.base import Risk, ToolContext, ToolResult, tool


def _repeat_label(every_s: float | None) -> str:
    if not every_s:
        return ""
    return " (weekdays)" if every_s == WEEKDAYS_EVERY else " (repeats)"


class ReminderArgs(BaseModel):
    text: str = Field(min_length=1, max_length=300, description="What to remind the user about")
    when: str = Field(
        description="Natural language: 'in 20 minutes', 'at 5pm', "
        "'tomorrow at 9am', 'every day at 8am'"
    )


def _schedule(ctx: ToolContext, text: str, when_text: str) -> ToolResult:
    now = datetime.now()
    try:
        when = parse_when(when_text, now)
    except TimeParseError as exc:
        return ToolResult.error(str(exc))
    try:
        rid = ctx.memory.add_reminder(text, when.due.timestamp(), when.every_s, ctx.session_id)
    except ValueError as exc:
        return ToolResult.error(str(exc))
    if ctx.scheduler:
        ctx.scheduler.poke()
    return ToolResult.success(
        f"#{rid} set for {when.describe(now)}: {text}",
        id=rid,
        due_at=when.due.timestamp(),
        every_s=when.every_s,
    )


@tool(
    "set_reminder",
    "Remind the user about something at a time (one-off or repeating)",
    tags=("productivity",),
)
async def set_reminder(args: ReminderArgs, ctx: ToolContext) -> ToolResult:
    return _schedule(ctx, args.text, args.when)


class RoutineArgs(BaseModel):
    instruction: str = Field(
        min_length=3,
        max_length=500,
        description="What Jarvis should do, e.g. 'brief me on the weather'",
    )
    when: str = Field(description="Usually repeating, e.g. 'every day at 8am'")


@tool(
    "create_routine",
    "Schedule Jarvis to carry out an instruction by itself at a time",
    risk=Risk.CONFIRM,
    tags=("productivity",),
)
async def create_routine(args: RoutineArgs, ctx: ToolContext) -> ToolResult:
    return _schedule(ctx, f"{ROUTINE_PREFIX} {args.instruction}", args.when)


class NoArgs(BaseModel):
    pass


@tool("list_reminders", "List pending reminders and routines", tags=("productivity",))
async def list_reminders(args: NoArgs, ctx: ToolContext) -> ToolResult:
    items = ctx.memory.pending_reminders()
    if not items:
        return ToolResult.success("No pending reminders.", reminders=[])
    lines = [
        f"#{r['id']} {datetime.fromtimestamp(r['due_at']).strftime('%a %d %b %H:%M')}"
        f"{_repeat_label(r['every_s'])}: {r['text']}"
        for r in items
    ]
    return ToolResult.success("\n".join(lines), reminders=items)


class CancelArgs(BaseModel):
    reminder_id: int


@tool("cancel_reminder", "Cancel a pending reminder or routine by id", tags=("productivity",))
async def cancel_reminder(args: CancelArgs, ctx: ToolContext) -> ToolResult:
    if ctx.memory.cancel_reminder(args.reminder_id):
        return ToolResult.success(f"Cancelled #{args.reminder_id}")
    return ToolResult.error(f"No pending reminder #{args.reminder_id}")
