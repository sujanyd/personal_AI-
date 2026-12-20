"""Run allow-listed commands inside the workspace.

No shell is involved (``create_subprocess_exec``), so pipes, ``;``, ``&&`` and ``$(…)`` are
plain text arguments, not code. The program must be on the allow-list, output is capped, and
the process is killed on timeout. The tool is DANGER tier, so a human approves each call.
"""

from __future__ import annotations

import asyncio
import os
import shlex
import sys
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, Field

from jarvis.tools.base import Risk, ToolContext, ToolResult, tool

MAX_OUTPUT = 12_000


@dataclass(slots=True)
class ProcessResult:
    code: int | None
    stdout: str
    stderr: str
    timed_out: bool

    @property
    def ok(self) -> bool:
        return self.code == 0 and not self.timed_out

    def summary(self) -> str:
        parts = []
        if self.stdout.strip():
            parts.append(self.stdout.strip())
        if self.stderr.strip():
            parts.append("[stderr]\n" + self.stderr.strip())
        status = "timed out" if self.timed_out else f"exit code {self.code}"
        return ("\n".join(parts) + f"\n({status})").strip()


def _limit_resources() -> None:  # pragma: no cover - runs in the child process
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (30, 30))
        resource.setrlimit(resource.RLIMIT_AS, (1 << 30, 1 << 30))
        resource.setrlimit(resource.RLIMIT_FSIZE, (50 << 20, 50 << 20))
    except (ImportError, ValueError, OSError):
        pass


async def run_process(
    argv: list[str], cwd: Path, timeout_s: float = 20.0, env: dict[str, str] | None = None
) -> ProcessResult:
    safe_env = {
        k: v
        for k, v in os.environ.items()
        if k in {"PATH", "HOME", "LANG", "LC_ALL", "TMPDIR", "SYSTEMROOT", "VIRTUAL_ENV"}
    }
    safe_env.update(env or {})
    proc = await asyncio.create_subprocess_exec(
        *argv,
        cwd=str(cwd),
        env=safe_env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
        stdin=asyncio.subprocess.DEVNULL,
        preexec_fn=_limit_resources if sys.platform != "win32" else None,
    )
    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout_s)
    except TimeoutError:
        proc.kill()
        out, err = await proc.communicate()
        return ProcessResult(
            None,
            out.decode(errors="replace")[:MAX_OUTPUT],
            err.decode(errors="replace")[:MAX_OUTPUT],
            True,
        )
    return ProcessResult(
        proc.returncode,
        out.decode(errors="replace")[:MAX_OUTPUT],
        err.decode(errors="replace")[:MAX_OUTPUT],
        False,
    )


class CommandArgs(BaseModel):
    command: str = Field(
        description="A single command line, e.g. 'git status' or 'ls -la src'",
        min_length=1,
        max_length=2000,
    )
    timeout_s: float = Field(20, ge=1, le=120)


# Flags that turn an innocent allow-listed program into "run anything" or "delete anything".
BLOCKED_FLAGS: dict[str, tuple[str, ...]] = {
    "find": (
        "-exec",
        "-execdir",
        "-ok",
        "-okdir",
        "-delete",
        "-fprint",
        "-fprint0",
        "-fprintf",
        "-fls",
    ),
    "python": ("-c",),
    "python3": ("-c",),
    "git": (
        "-c",
        "--exec-path",
        "--upload-pack",
        "--receive-pack",
        "--config-env",
        "core.sshcommand",
        "--output",
    ),
    "pip": ("--index-url", "-i", "--extra-index-url", "--trusted-host"),
}


def _looks_like_path(arg: str) -> bool:
    return arg.startswith(("/", "~", "..")) or "/" in arg or arg.startswith(".")


def check_args(program: str, argv: list[str], workspace: Path) -> None:
    """Refuse dangerous flags and any path that points outside the workspace."""
    blocked = BLOCKED_FLAGS.get(program, ())
    root = workspace.resolve()
    for arg in argv[1:]:
        flag = arg.split("=", 1)[0].lower()
        if flag in blocked or any(b in arg.lower() for b in blocked if b.startswith("core.")):
            raise PermissionError(f"'{program} {flag}' is not allowed")
        candidates = [arg] + ([arg.split("=", 1)[1]] if arg.startswith("-") and "=" in arg else [])
        for value in candidates:
            if value.startswith("-") or not _looks_like_path(value):
                continue
            if value.startswith("~"):
                raise PermissionError(f"path {value!r} is outside the workspace")
            try:
                target = Path(value) if Path(value).is_absolute() else root / value
                resolved = target.resolve()
            except (OSError, ValueError) as exc:
                raise PermissionError(f"bad path {value!r}") from exc
            if resolved != root and root not in resolved.parents:
                raise PermissionError(f"path {value!r} is outside the workspace")


def parse_command(command: str, allowlist: list[str], workspace: Path | None = None) -> list[str]:
    try:
        argv = shlex.split(command)
    except ValueError as exc:
        raise ValueError(f"can't parse command: {exc}") from exc
    if not argv:
        raise ValueError("empty command")
    program = Path(argv[0]).name
    if program not in allowlist:
        raise PermissionError(f"'{program}' is not on the allow-list ({', '.join(allowlist)})")
    if workspace is not None:
        check_args(program, argv, workspace)
    if program in {"python", "python3"}:
        argv[0] = sys.executable
    return argv


@tool(
    "run_command",
    "Run one allow-listed terminal command in the workspace",
    risk=Risk.DANGER,
    tags=("dev",),
    timeout_s=130,
)
async def run_command(args: CommandArgs, ctx: ToolContext) -> ToolResult:
    try:
        argv = parse_command(args.command, ctx.settings.shell_allowlist, ctx.settings.workspace_dir)
    except (ValueError, PermissionError) as exc:
        return ToolResult.error(str(exc))
    try:
        result = await run_process(argv, ctx.settings.workspace_dir, args.timeout_s)
    except FileNotFoundError:
        return ToolResult.error(f"'{argv[0]}' is not installed")
    return ToolResult(
        ok=result.ok,
        content=result.summary(),
        data={"exit_code": result.code, "timed_out": result.timed_out},
    )
