"""Code execution and the self-healing project builder.

``build_project`` is a small autonomous loop: Claude writes a project *and its tests*, Jarvis
runs the tests in a sandboxed subprocess, and on failure the traceback goes back to Claude for a
fix, up to ``max_attempts`` times. The loop and the sandbox are plain code (testable with a fake
model); only "write files" and "fix files" are delegated to the model.
"""

from __future__ import annotations

import re
import sys
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from jarvis.tools.base import Risk, ToolContext, ToolResult, tool
from jarvis.tools.files import WorkspaceError, resolve_in_workspace
from jarvis.tools.shell import run_process


class PythonArgs(BaseModel):
    code: str = Field(
        description="Python 3 source to run; print() what you want to see", max_length=50_000
    )
    timeout_s: float = Field(15, ge=1, le=60)


@tool(
    "run_python",
    "Execute a Python snippet in an isolated subprocess and return its output",
    risk=Risk.DANGER,
    tags=("dev",),
    timeout_s=70,
)
async def run_python(args: PythonArgs, ctx: ToolContext) -> ToolResult:
    with tempfile.TemporaryDirectory(prefix="jarvis-py-") as tmp:
        script = Path(tmp) / "snippet.py"
        script.write_text(args.code, encoding="utf-8")
        result = await run_process([sys.executable, "-I", str(script)], Path(tmp), args.timeout_s)
    return ToolResult(
        ok=result.ok,
        content=result.summary() or "(no output)",
        data={"exit_code": result.code, "timed_out": result.timed_out},
    )


FILES_SCHEMA: dict[str, Any] = {
    "type": "object",
    "properties": {
        "files": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"path": {"type": "string"}, "content": {"type": "string"}},
                "required": ["path", "content"],
                "additionalProperties": False,
            },
        },
        "notes": {"type": "string"},
    },
    "required": ["files", "notes"],
    "additionalProperties": False,
}

BUILDER_SYSTEM = """You are a senior Python engineer inside an automated build loop.
Return the COMPLETE contents of every file you create or change as JSON.
Rules: standard library only (pytest is available for tests); put tests in tests/test_*.py;
tests must be deterministic and must not touch the network; keep the project small and clean.
Only return files that need to be written; paths are relative to the project root."""


def _slug(name: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")
    return slug[:40] or "project"


def _write_files(root: Path, files: list[dict[str, str]]) -> list[str]:
    written = []
    for f in files:
        target = resolve_in_workspace(root, f["path"])
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(f["content"], encoding="utf-8")
        written.append(str(target.relative_to(root.resolve())))
    return written


def _snapshot(root: Path, limit: int = 40_000) -> str:
    chunks, total = [], 0
    for p in sorted(root.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        body = p.read_text("utf-8", errors="replace")
        piece = f"### {p.relative_to(root)}\n{body}\n"
        total += len(piece)
        if total > limit:
            break
        chunks.append(piece)
    return "\n".join(chunks)


class BuildArgs(BaseModel):
    name: str = Field(description="Short project name", min_length=1, max_length=60)
    spec: str = Field(description="What the program should do, in detail", min_length=10)
    max_attempts: int = Field(4, ge=1, le=6)


@tool(
    "build_project",
    "Autonomously write a small Python project with tests, run the tests, and self-fix "
    "failures until they pass",
    risk=Risk.DANGER,
    tags=("dev",),
    timeout_s=900,
)
async def build_project(args: BuildArgs, ctx: ToolContext) -> ToolResult:
    if ctx.llm is None:
        return ToolResult.error("build_project needs the online brain (set GOOGLE_API_KEY)")
    projects = ctx.settings.workspace_dir / "projects"
    try:
        root = resolve_in_workspace(ctx.settings.workspace_dir, f"projects/{_slug(args.name)}")
    except WorkspaceError as exc:  # pragma: no cover - slug cannot escape
        return ToolResult.error(str(exc))
    projects.mkdir(parents=True, exist_ok=True)
    root.mkdir(parents=True, exist_ok=True)

    prompt = f"Project: {args.name}\nSpecification:\n{args.spec}\nWrite the project and its tests."
    history: list[dict[str, Any]] = []
    for attempt in range(1, args.max_attempts + 1):
        reply = await ctx.llm.complete_json(BUILDER_SYSTEM, prompt, FILES_SCHEMA)
        try:
            written = _write_files(root, reply.get("files", []))
        except WorkspaceError as exc:
            return ToolResult.error(f"model tried to write outside the project: {exc}")
        # No bytecode cache: a fix written in the same second with the same file size would
        # otherwise be shadowed by the stale .pyc of the previous attempt.
        result = await run_process(
            [
                sys.executable,
                "-B",
                "-m",
                "pytest",
                "-q",
                "-x",
                "--no-header",
                "-p",
                "no:cacheprovider",
            ],
            root,
            timeout_s=120,
            env={"PYTHONDONTWRITEBYTECODE": "1"},
        )
        history.append({"attempt": attempt, "files": written, "passed": result.ok})
        ctx.bus.emit(
            "notice",
            session_id=ctx.session_id,
            message=f"build_project attempt {attempt}: "
            f"{'tests passed' if result.ok else 'tests failed'}",
        )
        if result.ok:
            rel = root.relative_to(ctx.settings.workspace_dir.resolve())
            return ToolResult.success(
                f"Built {rel} in {attempt} attempt(s); all tests pass.\n{reply.get('notes', '')}",
                path=str(rel),
                attempts=history,
            )
        prompt = (
            f"Project: {args.name}\nSpecification:\n{args.spec}\n\nCurrent files:\n"
            f"{_snapshot(root)}\n\nThe tests failed (attempt {attempt}). Output:\n"
            f"{result.summary()[-6000:]}\n\nFix the code (or a wrong test). Return only "
            f"the files that change."
        )
    return ToolResult.error(
        f"Tests still failing after {args.max_attempts} attempts", attempts=history
    )
