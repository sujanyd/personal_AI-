"""File tools, confined to a workspace folder.

Every path goes through :func:`resolve_in_workspace`, which resolves symlinks and ``..`` and
refuses anything that lands outside the workspace. The model never sees or touches the rest of
the disk.
"""

from __future__ import annotations

import shutil
from pathlib import Path

from pydantic import BaseModel, Field

from jarvis.tools.base import Risk, ToolContext, ToolResult, tool

MAX_READ_BYTES = 200_000
MAX_WRITE_BYTES = 1_000_000


class WorkspaceError(ValueError):
    pass


def resolve_in_workspace(workspace: Path, relative: str) -> Path:
    root = workspace.resolve()
    if "\x00" in relative:
        raise WorkspaceError("path contains a null byte")
    if len(relative) > 512 or relative.count("/") > 32:
        raise WorkspaceError("path is too long or too deeply nested")
    candidate = Path(relative.strip() or ".")
    if candidate.is_absolute():
        candidate = Path(*candidate.parts[1:])  # treat "/notes.txt" as workspace-relative
    try:
        target = (root / candidate).resolve()
    except (OSError, RuntimeError) as exc:  # symlink loops, over-long names
        raise WorkspaceError(f"invalid path {relative!r}: {exc}") from exc
    if target != root and root not in target.parents:
        raise WorkspaceError(f"{relative!r} is outside the workspace")
    return target


def _rel(workspace: Path, p: Path) -> str:
    return str(p.relative_to(workspace.resolve())) or "."


class ListArgs(BaseModel):
    path: str = Field(".", description="Folder inside the workspace")


@tool("list_files", "List files in a workspace folder", tags=("files",))
async def list_files(args: ListArgs, ctx: ToolContext) -> ToolResult:
    ws = ctx.settings.workspace_dir
    try:
        folder = resolve_in_workspace(ws, args.path)
    except WorkspaceError as exc:
        return ToolResult.error(str(exc))
    if not folder.is_dir():
        return ToolResult.error(f"{args.path} is not a folder")
    entries = sorted(folder.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))[:200]
    lines = [
        f"{_rel(ws, p)}/" if p.is_dir() else f"{_rel(ws, p)} ({p.stat().st_size} B)"
        for p in entries
    ]
    return ToolResult.success("\n".join(lines) or "(empty)", count=len(entries))


class ReadArgs(BaseModel):
    path: str


@tool("read_file", "Read a text file from the workspace", tags=("files",))
async def read_file(args: ReadArgs, ctx: ToolContext) -> ToolResult:
    try:
        target = resolve_in_workspace(ctx.settings.workspace_dir, args.path)
    except WorkspaceError as exc:
        return ToolResult.error(str(exc))
    if not target.is_file():
        return ToolResult.error(f"{args.path} does not exist")
    data = target.read_bytes()[:MAX_READ_BYTES]
    if b"\x00" in data[:1024]:
        return ToolResult.error(f"{args.path} looks like a binary file")
    text = data.decode("utf-8", errors="replace")
    truncated = target.stat().st_size > MAX_READ_BYTES
    return ToolResult.success(text + ("\n…[truncated]" if truncated else ""), truncated=truncated)


class WriteArgs(BaseModel):
    path: str
    content: str
    append: bool = False


@tool(
    "write_file",
    "Create or overwrite (or append to) a text file in the workspace",
    risk=Risk.CONFIRM,
    tags=("files",),
)
async def write_file(args: WriteArgs, ctx: ToolContext) -> ToolResult:
    if len(args.content.encode()) > MAX_WRITE_BYTES:
        return ToolResult.error("content too large (1 MB limit)")
    try:
        target = resolve_in_workspace(ctx.settings.workspace_dir, args.path)
    except WorkspaceError as exc:
        return ToolResult.error(str(exc))
    if target.is_dir() or target == ctx.settings.workspace_dir.resolve():
        return ToolResult.error(f"{args.path or '.'} is a folder; give a file name")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("a" if args.append else "w", encoding="utf-8") as fh:
        fh.write(args.content)
    verb = "Appended to" if args.append else "Wrote"
    return ToolResult.success(
        f"{verb} {_rel(ctx.settings.workspace_dir, target)} ({len(args.content)} chars)"
    )


class DeleteArgs(BaseModel):
    path: str


@tool("delete_path", "Delete a file or folder in the workspace", risk=Risk.DANGER, tags=("files",))
async def delete_path(args: DeleteArgs, ctx: ToolContext) -> ToolResult:
    ws = ctx.settings.workspace_dir
    try:
        target = resolve_in_workspace(ws, args.path)
    except WorkspaceError as exc:
        return ToolResult.error(str(exc))
    if target == ws.resolve():
        return ToolResult.error("refusing to delete the whole workspace")
    if not target.exists():
        return ToolResult.error(f"{args.path} does not exist")
    if target.is_dir():
        shutil.rmtree(target)
    else:
        target.unlink()
    return ToolResult.success(f"Deleted {args.path}")


class SearchArgs(BaseModel):
    query: str = Field(min_length=1, description="Text to look for (case-insensitive)")
    path: str = "."


@tool("search_files", "Find files whose name or contents contain some text", tags=("files",))
async def search_files(args: SearchArgs, ctx: ToolContext) -> ToolResult:
    ws = ctx.settings.workspace_dir
    try:
        root = resolve_in_workspace(ws, args.path)
    except WorkspaceError as exc:
        return ToolResult.error(str(exc))
    needle = args.query.lower()
    hits: list[str] = []
    ws_root = ws.resolve()
    for p in root.rglob("*"):
        if len(hits) >= 50:
            break
        # never follow a symlink out of the workspace (it could point at /etc/passwd)
        if p.is_symlink() and ws_root not in p.resolve().parents:
            continue
        if not p.is_file():
            continue
        if needle in p.name.lower():
            hits.append(f"{_rel(ws, p)} (name)")
            continue
        if p.stat().st_size > MAX_READ_BYTES:
            continue
        try:
            for lineno, line in enumerate(p.read_text("utf-8").splitlines(), 1):
                if needle in line.lower():
                    hits.append(f"{_rel(ws, p)}:{lineno}: {line.strip()[:120]}")
                    break
        except (UnicodeDecodeError, OSError):
            continue
    return ToolResult.success("\n".join(hits) or f"No matches for {args.query!r}", count=len(hits))
