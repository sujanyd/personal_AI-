# Development Status

**Project:** `jarvis-assistant` (v1.0.0)  
**Baseline Date:** 2026-12-24  
**Status:** Healthy, tested, and ready for major feature development.

## Baseline Verification
- **Tests (`uv run --extra dev pytest -q`):** 335 passed (0 failed, 0 skipped).
- **Linter (`uv run --extra dev ruff check src tests`):** Passed.
- **Formatter (`uv run --extra dev ruff format --check src tests`):** 53 files formatted, 0 issues.
- **Type Checker (`uv run --extra dev mypy src`):** 0 issues across 31 source files.

## Implemented Capabilities
- **Entry Points:** Desktop launcher (`Jarvis.py` with `uv` + `pip` fallback), CLI (`jarvis app|serve|chat|ask|tools|stats|mcp`), FastAPI server (`src/jarvis/server/app.py`), and MCP stdio server (`src/jarvis/mcp_server.py`).
- **Brain & Routing:** Multi-step tool-calling `Agent` (`src/jarvis/brain/agent.py`), Gemini streaming client with `thoughtSignature` preservation, busy cooldown, and jittered exponential backoff (`src/jarvis/brain/gemini.py`), Claude backend (`src/jarvis/brain/llm.py`), and offline deterministic router (`src/jarvis/brain/router.py`).
- **Tools & Plugins:** 29 built-in tools (`src/jarvis/tools/*`) plus dynamic plugin loading (`plugins/`).
- **Safety & Approvals:** `ApprovalGate` (`ask`, `auto`, `deny`) with per-session `"Always allow"` memory (`src/jarvis/approvals.py`) and SSRF protection (`src/jarvis/tools/web.py`).
- **Memory & Scheduling:** SQLite persistence (`src/jarvis/memory/store.py`) with hashing embeddings (`src/jarvis/memory/embed.py`), daily backups, and background `Scheduler` (`src/jarvis/scheduler.py`).
- **Frontend:** Vanilla HTML/CSS/JS dark-mode HUD (`src/jarvis/server/static/`) + `pywebview` desktop wrapper (`src/jarvis/desktop.py`).

## Known Technical Debt & Fragile Areas
1. **Web Search Reliability:** DuckDuckGo HTML scraping (`tools/web.py`) is vulnerable to `202 Accepted` rate-limiting/bot challenges, falling back to Wikipedia (not suitable for current news).
2. **Semantic Memory:** Hashing embedder (`memory/embed.py`) misses pure synonyms and paraphrasing.
3. **Host-Level Tool Execution:** Shell and Python code tools execute directly on the host rather than inside an isolated sandbox.
4. **macOS Desktop Voice:** `pywebview` on macOS uses WebKit, which lacks the Web Speech API, requiring a browser fallback for voice input.
5. **Single-Agent Loop:** `Agent` is currently a single-turn-loop orchestrator without native sub-agent delegation or parallel workflow execution.
