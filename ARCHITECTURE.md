# Architecture

## High-Level Overview
Jarvis is a local-first, event-driven personal AI assistant composed in `src/jarvis/app.py` (`create_jarvis`).

```text
Frontend HUD (index.html / style.css / app.js)  <-- HTTP + WebSocket -->  FastAPI (server/app.py)
Desktop Window (pywebview / desktop.py)                                          |
CLI (cli.py) --------------------------------------------------------------------+
                                                                                 v
                                                                          JarvisApp (app.py)
                                                                                 |
          +------------------+-------------------+-------------------+-----------+
          v                  v                   v                   v
     Agent Loop          EventBus          ApprovalGate          Scheduler
  (brain/agent.py)      (events.py)       (approvals.py)       (scheduler.py)
          |                                                          |
          +---> Router / LLM (gemini.py, llm.py)                     |
          +---> ToolRegistry (29 tools + plugins/)                   |
          +---> MemoryStore (SQLite + embed.py) <--------------------+
```

## Key Subsystems
- **Composition Root (`src/jarvis/app.py`):** Instantiates `EventBus`, `MemoryStore`, `ApprovalGate`, `ToolRegistry`, `Scheduler`, `LLM`, and `Agent`.
- **EventBus (`src/jarvis/events.py`):** Bounded async pub/sub (`queue_size=1000`). Slow subscribers drop events rather than blocking the agent.
- **ApprovalGate (`src/jarvis/approvals.py`):** Intercepts `CONFIRM` and `DANGER` tool calls, emits `approval.requested`, and awaits user decision with configurable timeout (`120s` default) and per-session allowlists.
- **Agent (`src/jarvis/brain/agent.py`):** Executes up to `max_agent_steps` (8) per turn, streaming deltas to `EventBus` and persisting turns to `MemoryStore`.
- **MemoryStore (`src/jarvis/memory/store.py`):** SQLite database storing messages, durable facts, reminders, and traces, with automatic daily backups (`backups_to_keep=7`).
- **Frontend (`src/jarvis/server/static/`):** Zero-build vanilla JS/CSS/HTML HUD featuring a 640×640 canvas orb, live system telemetry gauges, voice/TTS controls, chat composer, and real-time tool/thinking activity rail.
