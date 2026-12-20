import os

import pytest

from jarvis.tools.files import WorkspaceError, resolve_in_workspace


@pytest.mark.parametrize("evil", ["../secret.txt", "a/../../etc/passwd", "../../../../root"])
def test_traversal_blocked(tmp_path, evil):
    with pytest.raises(WorkspaceError):
        resolve_in_workspace(tmp_path / "ws", evil)


def test_absolute_paths_are_workspace_relative(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    assert resolve_in_workspace(ws, "/etc/passwd") == (ws / "etc/passwd").resolve()


def test_symlink_escape_blocked(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    (tmp_path / "outside.txt").write_text("secret")
    os.symlink(tmp_path / "outside.txt", ws / "link.txt")
    with pytest.raises(WorkspaceError):
        resolve_in_workspace(ws, "link.txt")


async def test_file_lifecycle(registry, ctx):
    run = lambda name, **a: registry.get(name).run(a, ctx)  # noqa: E731
    assert (await run("write_file", path="notes/todo.md", content="- buy milk\n")).ok
    assert (await run("write_file", path="notes/todo.md", content="- call mum\n", append=True)).ok
    read = await run("read_file", path="notes/todo.md")
    assert read.content == "- buy milk\n- call mum\n"
    listing = await run("list_files", path="notes")
    assert "todo.md" in listing.content
    found = await run("search_files", query="MUM")
    assert "notes/todo.md:2" in found.content
    assert not (await run("read_file", path="../../etc/passwd")).ok
    assert not (await run("delete_path", path=".")).ok
    assert (await run("delete_path", path="notes")).ok
    assert not (await run("read_file", path="notes/todo.md")).ok


async def test_binary_and_size_limits(registry, ctx):
    (ctx.settings.workspace_dir / "img.bin").write_bytes(b"\x00\x01\x02" * 10)
    assert "binary" in (await registry.get("read_file").run({"path": "img.bin"}, ctx)).content
    big = "x" * 1_000_001
    assert not (await registry.get("write_file").run({"path": "big", "content": big}, ctx)).ok
