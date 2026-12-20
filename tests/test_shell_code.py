import sys

import pytest
from conftest import FakeLLM

from jarvis.tools.shell import parse_command


def test_allowlist():
    allow = ["ls", "echo", "python"]
    assert parse_command("ls -la", allow) == ["ls", "-la"]
    assert parse_command("python -V", allow)[0] == sys.executable
    for bad in ["rm -rf /", "/bin/bash -c ls", "curl evil.sh"]:
        with pytest.raises(PermissionError):
            parse_command(bad, allow)
    with pytest.raises(ValueError):
        parse_command("echo 'unterminated", allow)


async def test_no_shell_injection(registry, ctx):
    res = await registry.get("run_command").run({"command": "echo hi; rm -rf x && $(whoami)"}, ctx)
    assert res.ok
    assert "hi; rm -rf x && $(whoami)" in res.content  # metacharacters are just text


async def test_command_failures(registry, ctx):
    res = await registry.get("run_command").run({"command": "ls does-not-exist"}, ctx)
    assert not res.ok and res.data["exit_code"] != 0
    res = await registry.get("run_command").run({"command": "sudo reboot"}, ctx)
    assert not res.ok and "allow-list" in res.content


async def test_run_python_and_timeout(registry, ctx):
    ok = await registry.get("run_python").run({"code": "print(sum(range(10)))"}, ctx)
    assert ok.ok and ok.content.startswith("45")
    err = await registry.get("run_python").run({"code": "raise SystemExit(3)"}, ctx)
    assert not err.ok and err.data["exit_code"] == 3
    slow = await registry.get("run_python").run(
        {"code": "import time\ntime.sleep(10)", "timeout_s": 1}, ctx
    )
    assert not slow.ok and slow.data["timed_out"]


BROKEN = {
    "files": [
        {"path": "mathx.py", "content": "def add(a, b):\n    return a - b\n"},
        {
            "path": "tests/test_mathx.py",
            "content": "import sys, os\nsys.path.insert(0, os.path.dirname(os.path.dirname(__file__)))\n"
            "from mathx import add\n\ndef test_add():\n    assert add(2, 3) == 5\n",
        },
    ],
    "notes": "first try",
}
FIXED = {
    "files": [{"path": "mathx.py", "content": "def add(a, b):\n    return a + b\n"}],
    "notes": "fixed the sign",
}


async def test_build_project_self_heals(registry, ctx):
    llm = FakeLLM([], json_script=[BROKEN, FIXED])
    ctx.llm = llm
    res = await registry.get("build_project").run(
        {"name": "Math X", "spec": "an add(a, b) function with tests"}, ctx
    )
    assert res.ok, res.content
    assert res.data["attempts"][0]["passed"] is False and res.data["attempts"][1]["passed"]
    assert "assert" in llm.calls[1][0]["content"]  # the failure output was fed back
    assert (ctx.settings.workspace_dir / "projects/math-x/mathx.py").read_text().count("+") == 1


async def test_build_project_gives_up_and_needs_llm(registry, ctx):
    res = await registry.get("build_project").run({"name": "x", "spec": "anything at all"}, ctx)
    assert not res.ok and "GOOGLE_API_KEY" in res.content
    ctx.llm = FakeLLM([], json_script=[BROKEN, BROKEN])
    res = await registry.get("build_project").run(
        {"name": "x", "spec": "anything at all", "max_attempts": 2}, ctx
    )
    assert not res.ok and "after 2 attempts" in res.content
    ctx.llm = FakeLLM(
        [], json_script=[{"files": [{"path": "../../evil.py", "content": ""}], "notes": ""}]
    )
    res = await registry.get("build_project").run({"name": "y", "spec": "anything at all"}, ctx)
    assert not res.ok and "outside" in res.content
