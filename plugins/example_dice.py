"""Example plugin: drop any *.py file in plugins/ and its @tool functions become Jarvis tools.

Ask: "roll 3 dice" (with Claude connected) and Jarvis will call this.
"""

import secrets

from pydantic import BaseModel, Field

from jarvis.tools.base import ToolContext, ToolResult, tool


class DiceArgs(BaseModel):
    count: int = Field(1, ge=1, le=20, description="How many dice")
    sides: int = Field(6, ge=2, le=1000, description="Sides per die")


@tool("roll_dice", "Roll one or more dice", tags=("fun",))
async def roll_dice(args: DiceArgs, ctx: ToolContext) -> ToolResult:
    rolls = [secrets.randbelow(args.sides) + 1 for _ in range(args.count)]
    return ToolResult.success(f"Rolled {rolls} (total {sum(rolls)})", rolls=rolls)
