# J.A.R.V.I.S. Deployment Guide

J.A.R.V.I.S. supports **local desktop**, **self-hosted server**, and **containerized / future hosted** deployments while remaining local-first with optional cloud AI providers.

---

## 1. Reproducible Installation

### Using `uv` (Recommended)
```bash
uv sync --extra desktop   # Desktop + server
# or for headless server:
uv sync
```

### Using `pip`
```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[desktop]"
```

---

## 2. Environment & Credential Setup
1. Copy `.env.example` to `.env` (never commit `.env` or bake it into container images).
2. Optional online brain keys:
   - `GOOGLE_API_KEY` (Gemini) or `ANTHROPIC_API_KEY` (Claude).
   - If omitted, J.A.R.V.I.S. runs in **offline mode** with deterministic local tools.
3. **Network & Auth Security:**
   - Default bind is `127.0.0.1:8765` (local-only).
   - If exposing on a LAN or public host (`JARVIS_HOST=0.0.0.0`), you **must** set `JARVIS_API_TOKEN` and place it behind a TLS reverse proxy.

---

## 3. Deployment Modes

### A. Local Desktop
- Double-click `Jarvis.py` or run `uv run python Jarvis.py` (uses `pywebview`).

### B. Self-Hosted Server
```bash
uv run jarvis serve --host 127.0.0.1 --port 8765
```

### C. Containerized (`Dockerfile` / `docker-compose.yml`)
```bash
docker compose up --build -d
```
- Mount `./data` as a persistent volume for SQLite databases, backups, and logs.
- Pass secrets via runtime environment variables (`--env-file .env`), never `COPY .env` into the image.

---

## 4. Operations: Health, Logs, Backups, Recovery & Upgrades
- **Health Check:** `GET /healthz` returns `200 OK`.
- **Logging:** Rotating logs are written to `data/logs/jarvis.log` (2 MB max, 3 backups) and `stderr`.
- **Backups & Restoration:** Daily SQLite backups are stored in `data/backups/` (`backups_to_keep=7`). To restore, stop J.A.R.V.I.S. and copy the desired backup `.db` over `data/jarvis.db`.
- **Startup Recovery:** `DistributedTaskRunner.recover_on_startup()` resets interrupted `RUNNING` tasks to `READY` without duplicating `COMPLETED` tasks.
- **Database Migrations:** `jarvis.migrations.run_migrations(db_path)` tracks applied versions in `schema_migrations` so upgrades preserve existing user data.
- **Graceful Shutdown:** `SIGINT` / `SIGTERM` triggers `Jarvis.stop()` to cancel the scheduler and close SQLite connections cleanly.
- **Upgrades & Rollback:** Back up `data/`, pull the new version, run `uv sync`, and restart. To roll back, check out the previous git tag/commit and restore the pre-upgrade backup if needed.

---

## 5. Platform-Specific Limitations
- **macOS Desktop (`pywebview`):** Uses WebKit, which lacks the Web Speech API; voice input opens in Chrome/Edge or uses text input.
- **Headless Linux:** `pywebview` desktop mode requires a display server; use `jarvis serve` or Docker instead.
