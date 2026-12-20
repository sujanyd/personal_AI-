import asyncio

import pytest
from pydantic import BaseModel, Field

from jarvis.tools.base import Risk, Tool, ToolRegistry, ToolResult, load_plugins, tool


class EchoArgs(BaseModel):
    text: str = Field(min_length=1)
    times: int = Field(1, ge=1, le=3)


async def echo(args: EchoArgs, ctx) -> ToolResult:
    return ToolResult.success(args.text * args.times)


async def slow(args: EchoArgs, ctx) -> ToolResult:
    await asyncio.sleep(5)
    return ToolResult.success("never")


async def boom(args: EchoArgs, ctx) -> ToolResult:
    raise RuntimeError("kaboom")


def test_schema_is_strict_and_anthropic_shaped():
    t = Tool("echo", "Echo text", EchoArgs, echo, Risk.CONFIRM)
    spec = t.to_anthropic()
    assert spec["name"] == "echo"
    assert "[risk: confirm]" in spec["description"]
    assert spec["input_schema"]["additionalProperties"] is False
    assert spec["input_schema"]["required"] == ["text"]
    assert spec["eager_input_streaming"] is True


async def test_run_validates_input(ctx):
    t = Tool("echo", "Echo", EchoArgs, echo)
    ok = await t.run({"text": "ab", "times": 2}, ctx)
    assert ok.ok and ok.content == "abab"
    bad = await t.run({"text": "", "times": 9}, ctx)
    assert not bad.ok
    assert "text" in bad.content and "times" in bad.content


async def test_timeout_and_crash_are_contained(ctx):
    assert (
        await Tool("slow", "", EchoArgs, slow, timeout_s=0.05).run({"text": "x"}, ctx)
    ).content == "slow timed out"
    res = await Tool("boom", "", EchoArgs, boom).run({"text": "x"}, ctx)
    assert not res.ok and "kaboom" in res.content


def test_registry_rejects_duplicates():
    reg = ToolRegistry()
    reg.register(Tool("echo", "", EchoArgs, echo))
    with pytest.raises(ValueError):
        reg.register(Tool("echo", "", EchoArgs, echo))


def test_decorator_enforces_signature():
    with pytest.raises(TypeError):

        @tool("bad_sync", "")
        def not_async(args: EchoArgs, ctx):  # type: ignore[misc]
            return None

    with pytest.raises(TypeError):

        @tool("bad_model", "")
        async def no_model(args: dict, ctx):
            return None


def test_builtin_registry(registry):
    names = {t.name for t in registry.all()}
    assert {
        "get_time",
        "calculate",
        "remember",
        "set_reminder",
        "run_command",
        "build_project",
        "weather",
        "write_file",
    } <= names
    risks = {t.name: t.risk for t in registry.all()}
    assert risks["run_command"] == Risk.DANGER
    assert risks["write_file"] == Risk.CONFIRM
    assert risks["get_time"] == Risk.SAFE


def test_plugins_are_loaded(tmp_path):
    (tmp_path / "hello.py").write_text(
        "from pydantic import BaseModel\n"
        "from jarvis.tools.base import tool, ToolResult\n"
        "class A(BaseModel):\n    name: str\n"
        "@tool('plugin_hello', 'say hi')\n"
        "async def hello(args: A, ctx):\n    return ToolResult.success('hi ' + args.name)\n"
    )
    (tmp_path / "broken.py").write_text("raise ImportError('nope')\n")
    (tmp_path / "_private.py").write_text("raise SystemExit\n")
    assert load_plugins(tmp_path) == ["hello"]
    from jarvis.tools.base import build_registry

    assert "plugin_hello" in build_registry(tmp_path)
