"""Clock, calculator and unit conversion: small, safe, and used constantly."""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Callable
from datetime import datetime
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError, available_timezones

from pydantic import BaseModel, Field

from jarvis.tools.base import ToolContext, ToolResult, tool


class TimeArgs(BaseModel):
    timezone: str | None = Field(
        None,
        max_length=60,
        description="IANA zone such as 'Asia/Kolkata', or a city / country such as 'Tokyo'; "
        "default local",
    )


# Places people say that aren't the last part of an IANA zone name
_TZ_ALIASES = {
    "india": "Asia/Kolkata",
    "delhi": "Asia/Kolkata",
    "new delhi": "Asia/Kolkata",
    "mumbai": "Asia/Kolkata",
    "bangalore": "Asia/Kolkata",
    "bengaluru": "Asia/Kolkata",
    "chennai": "Asia/Kolkata",
    "hyderabad": "Asia/Kolkata",
    "calcutta": "Asia/Kolkata",
    "japan": "Asia/Tokyo",
    "china": "Asia/Shanghai",
    "beijing": "Asia/Shanghai",
    "uk": "Europe/London",
    "england": "Europe/London",
    "britain": "Europe/London",
    "france": "Europe/Paris",
    "germany": "Europe/Berlin",
    "spain": "Europe/Madrid",
    "italy": "Europe/Rome",
    "russia": "Europe/Moscow",
    "uae": "Asia/Dubai",
    "abu dhabi": "Asia/Dubai",
    "singapore": "Asia/Singapore",
    "australia": "Australia/Sydney",
    "canberra": "Australia/Sydney",
    "new zealand": "Pacific/Auckland",
    "nz": "Pacific/Auckland",
    "brazil": "America/Sao_Paulo",
    "rio": "America/Sao_Paulo",
    "usa": "America/New_York",
    "us": "America/New_York",
    "america": "America/New_York",
    "nyc": "America/New_York",
    "washington": "America/New_York",
    "boston": "America/New_York",
    "miami": "America/New_York",
    "san francisco": "America/Los_Angeles",
    "sf": "America/Los_Angeles",
    "seattle": "America/Los_Angeles",
    "la": "America/Los_Angeles",
    "california": "America/Los_Angeles",
    "texas": "America/Chicago",
    "dallas": "America/Chicago",
    "houston": "America/Chicago",
    "canada": "America/Toronto",
    "pakistan": "Asia/Karachi",
    "bangladesh": "Asia/Dhaka",
    "nepal": "Asia/Kathmandu",
    "sri lanka": "Asia/Colombo",
    "korea": "Asia/Seoul",
    "south korea": "Asia/Seoul",
    "indonesia": "Asia/Jakarta",
    "egypt": "Africa/Cairo",
    "kenya": "Africa/Nairobi",
    "nigeria": "Africa/Lagos",
    "south africa": "Africa/Johannesburg",
    "utc": "UTC",
    "gmt": "UTC",
}


def resolve_timezone(name: str) -> tuple[ZoneInfo, str]:
    """A zone for an IANA name, a city ('Tokyo', 'new york') or a country; plus a label."""
    raw = name.strip()
    key = re.sub(r"\s+", " ", raw.lower().strip(" ?.!,"))
    if key in _TZ_ALIASES:
        return ZoneInfo(_TZ_ALIASES[key]), raw.strip(" ?.!,").title()
    try:
        return ZoneInfo(raw), raw
    except (ZoneInfoNotFoundError, ValueError):
        pass
    city = key.replace(" ", "_")
    for zone in sorted(available_timezones()):
        if zone.lower().rsplit("/", 1)[-1] == city:
            return ZoneInfo(zone), raw.strip(" ?.!,").title()
    raise ZoneInfoNotFoundError(name)


@tool("get_time", "Current date and time, optionally in another timezone", tags=("utility",))
async def get_time(args: TimeArgs, ctx: ToolContext) -> ToolResult:
    label = ""
    try:
        if args.timezone:
            zone, label = resolve_timezone(args.timezone)
            now = datetime.now(zone)
        else:
            now = datetime.now().astimezone()
    except ZoneInfoNotFoundError:
        return ToolResult.error(f"Unknown timezone or place {args.timezone!r}")
    text = now.strftime("%A %d %B %Y, %H:%M %Z").strip()
    if label and "/" not in label and label.upper() != now.strftime("%Z"):
        text = f"{text} in {label}"
    return ToolResult.success(text, iso=now.isoformat())


_BINOPS: dict[type, Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY: dict[type, Callable[[float], float]] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS: dict[str, Callable[..., float]] = {
    name: getattr(math, name)
    for name in (
        "sqrt",
        "sin",
        "cos",
        "tan",
        "asin",
        "acos",
        "atan",
        "log",
        "log10",
        "log2",
        "exp",
        "floor",
        "ceil",
        "factorial",
        "radians",
        "degrees",
    )
}
_FUNCS.update({"abs": abs, "round": round, "min": min, "max": max})
_CONSTS = {"pi": math.pi, "e": math.e, "tau": math.tau}


class CalcError(ValueError):
    pass


def safe_eval(expression: str) -> float:
    """Evaluate arithmetic without eval(): walk a whitelisted AST."""
    expression = expression.replace("^", "**").replace("×", "*").replace("÷", "/")
    if len(expression) > 500:
        raise CalcError("expression too long (500 characters max)")
    try:
        tree = ast.parse(expression, mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise CalcError(f"not a valid expression: {expression!r}") from exc

    def walk(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, int | float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BINOPS:
            left, right = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise CalcError("exponent too large")
            return _BINOPS[type(node.op)](left, right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY:
            return _UNARY[type(node.op)](walk(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id in _FUNCS
            and not node.keywords
        ):
            if node.func.id == "factorial" and walk(node.args[0]) > 500:
                raise CalcError("factorial argument too large")
            return _FUNCS[node.func.id](*(walk(a) for a in node.args))
        raise CalcError(f"unsupported element: {ast.dump(node)[:60]}")

    try:
        return walk(tree)
    except ZeroDivisionError as exc:
        raise CalcError("division by zero") from exc


def format_number(value: float) -> str:
    if isinstance(value, int) and abs(value) >= 10**30:
        digits = str(abs(value))  # don't read out a 3,000-digit integer (or overflow a float)
        sign = "-" if value < 0 else ""
        return f"{sign}{digits[0]}.{digits[1:7]}e+{len(digits) - 1}"
    if isinstance(value, float) and value.is_integer() and abs(value) < 1e15:
        return str(int(value))
    if isinstance(value, float):
        return f"{value:.10g}"
    return str(value)


class CalcArgs(BaseModel):
    expression: str = Field(
        max_length=500, description="Arithmetic, e.g. '(3+4)*2^5' or 'sqrt(2)*pi'"
    )


@tool(
    "calculate",
    "Evaluate a maths expression exactly (never do arithmetic in your head)",
    tags=("utility",),
)
async def calculate(args: CalcArgs, ctx: ToolContext) -> ToolResult:
    try:
        value = safe_eval(args.expression)
        if isinstance(value, float) and not math.isfinite(value):
            raise CalcError("the result is too large (or not a real number)")
    except (CalcError, TypeError, ValueError, OverflowError, RecursionError) as exc:
        return ToolResult.error(str(exc))
    return ToolResult.success(f"{args.expression} = {format_number(value)}", value=value)


# factor to a base unit per dimension; temperature handled separately
_UNITS: dict[str, tuple[str, float]] = {
    "m": ("length", 1),
    "km": ("length", 1000),
    "cm": ("length", 0.01),
    "mm": ("length", 0.001),
    "mi": ("length", 1609.344),
    "mile": ("length", 1609.344),
    "miles": ("length", 1609.344),
    "ft": ("length", 0.3048),
    "feet": ("length", 0.3048),
    "in": ("length", 0.0254),
    "inch": ("length", 0.0254),
    "inches": ("length", 0.0254),
    "yd": ("length", 0.9144),
    "kg": ("mass", 1),
    "g": ("mass", 0.001),
    "lb": ("mass", 0.45359237),
    "lbs": ("mass", 0.45359237),
    "oz": ("mass", 0.028349523125),
    "l": ("volume", 1),
    "ml": ("volume", 0.001),
    "gal": ("volume", 3.785411784),
    "s": ("time", 1),
    "min": ("time", 60),
    "h": ("time", 3600),
    "day": ("time", 86400),
    "kmh": ("speed", 1 / 3.6),
    "mph": ("speed", 0.44704),
    "mps": ("speed", 1),
    "b": ("data", 1),
    "kb": ("data", 1e3),
    "mb": ("data", 1e6),
    "gb": ("data", 1e9),
    "tb": ("data", 1e12),
}
_TEMPS = {"c", "f", "k", "celsius", "fahrenheit", "kelvin"}


def convert(value: float, src: str, dst: str) -> float:
    src, dst = src.lower().strip().rstrip("."), dst.lower().strip().rstrip(".")
    if src in _TEMPS and dst in _TEMPS:
        s, d = src[0], dst[0]
        c = {"c": value, "f": (value - 32) * 5 / 9, "k": value - 273.15}[s]
        return {"c": c, "f": c * 9 / 5 + 32, "k": c + 273.15}[d]
    if src not in _UNITS or dst not in _UNITS:
        raise ValueError(f"unknown unit {src if src not in _UNITS else dst!r}")
    (sd, sf), (dd, df) = _UNITS[src], _UNITS[dst]
    if sd != dd:
        raise ValueError(f"can't convert {sd} to {dd}")
    return value * sf / df


class ConvertArgs(BaseModel):
    value: float
    from_unit: str = Field(description="e.g. km, mi, kg, lb, c, f, gb")
    to_unit: str


@tool(
    "convert_units",
    "Convert between units of length, mass, volume, speed, data, temperature",
    tags=("utility",),
)
async def convert_units(args: ConvertArgs, ctx: ToolContext) -> ToolResult:
    try:
        out = convert(args.value, args.from_unit, args.to_unit)
    except ValueError as exc:
        return ToolResult.error(str(exc))
    src = f"{format_number(args.value)} {args.from_unit}"
    return ToolResult.success(f"{src} = {format_number(round(out, 6))} {args.to_unit}", value=out)
