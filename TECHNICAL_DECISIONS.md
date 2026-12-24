# Technical Decisions

1. **Local-First SQLite Storage (`memory/store.py`):** Chosen over external vector/document databases to keep installation zero-dependency, single-file, and trivially backupable (`data/backups/`).
2. **Bounded Async EventBus (`events.py`):** Uses per-subscriber `asyncio.Queue(maxsize=1000)` with drop-on-full semantics so a disconnected or slow UI client never stalls the agent loop.
3. **Zero-Build Vanilla Frontend (`server/static/`):** Plain HTML/CSS/JS avoids Node/bundler complexity and keeps `Jarvis.py` double-click launch fast.
4. **Plain REST Streaming for Gemini (`brain/gemini.py`):** Uses `httpx` directly instead of a heavy SDK, making `thoughtSignature` preservation, busy cooldowns, and `MockTransport` testing straightforward.
5. **Explicit Risk Tiers & Session Allowlists (`approvals.py`):** Tools declare `SAFE`, `CONFIRM`, or `DANGER` so side effects are gated by default while avoiding repetitive prompts within a session.
6. **`uv`-First Launcher with `pip` Fallback (`Jarvis.py`):** Uses `uv sync --extra desktop` when `uv` is present (since `uv` venvs omit `pip` by default) and falls back to `venv` + `pip`.
