# Implementation Roadmap

Recommended order for major feature development on top of the verified v1.0.0 baseline:

## Phase 1: Reliability & Core Foundations
1. **Search API Integration:** Add optional Tavily/Brave/Serper backend in `tools/web.py` to eliminate DuckDuckGo `202` rate-limit failures.
2. **Semantic Embeddings:** Upgrade `memory/embed.py` from hashing to a lightweight local sentence-embedding model (or Gemini embeddings) for accurate `recall`.
3. **Persistent Background Jobs:** Extend `scheduler.py` so long-running tasks and reminders survive restarts with native OS notifications.

## Phase 2: Multi-Agent & Autonomous Workflows
4. **Task & Sub-Agent Delegation:** Introduce a task graph / sub-agent runner on top of `Agent` and `EventBus` so complex goals can be decomposed and executed in parallel.
5. **Agent-to-Agent Communication & Shared Memory:** Scope `MemoryStore` into shared workspace memory + per-agent scratchpads.
6. **Failure Recovery & Checkpointing:** Persist intermediate step states so failed workflows can resume from the last successful step.

## Phase 3: Sandboxing & Native Desktop Experience
7. **Sandboxed Execution:** Isolate `tools/shell.py` and `tools/code.py` in a container or OS sandbox (`sandbox-exec` / Docker).
8. **Native Desktop Voice:** Add local microphone capture + Whisper transcription for macOS `pywebview` where Web Speech API is unavailable.
