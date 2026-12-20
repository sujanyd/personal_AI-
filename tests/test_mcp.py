import pytest

pytest.importorskip("mcp")


async def test_mcp_exports_safe_tools(settings, monkeypatch):
    import jarvis.mcp_server as m

    monkeypatch.setattr(
        m, "create_jarvis", lambda: __import__("jarvis.app").app.create_jarvis(settings)
    )
    server = m.build_server()
    names = {t.name for t in await server.list_tools()}
    assert "calculate" in names and "remember" in names
    assert "run_command" not in names and "write_file" not in names
    res = await server.call_tool("calculate", {"expression": "6*7"})
    assert res.content[0].text == "6*7 = 42"

    monkeypatch.setenv("JARVIS_MCP_ALLOW_RISKY", "1")
    risky = {t.name: t for t in await m.build_server().list_tools()}
    assert risky["run_command"].annotations.destructive_hint is True
