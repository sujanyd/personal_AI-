# J.A.R.V.I.S.

**A voice-first personal AI assistant that can actually do things, and asks before it does anything risky.**

Talk to it in its own desktop window or the browser ("Jarvis, remind me at 6 to call mum"), let it
look at your screen, have it remember you and every conversation you've had, run routines on a
schedule, manage files, search the web, and write *and test* small programs on its own. Google
Gemini is the brain (Claude is still supported); a permission gate, a sandbox and a trace log keep
it honest.

![CI](https://github.com/sujanyd/personal_AI-/actions/workflows/ci.yml/badge.svg)
![tests](https://img.shields.io/badge/tests-334%20passing-brightgreen)
![coverage](https://img.shields.io/badge/coverage-93%25-brightgreen)
![python](https://img.shields.io/badge/python-3.11%20|%203.12%20|%203.13-blue)
![license](https://img.shields.io/badge/license-MIT-lightgrey)

![The HUD](docs/screenshots/hud.png)

## Highlights

| | |
|---|---|
| **Its own app window** | Double-click `Jarvis.py` (or run `jarvis app`) and Jarvis opens in a desktop window. No terminal, no browser tab. |
| **Fast replies** | Gemini 3.5 Flash-Lite answers in about 2 to 3 seconds. If a model is busy, Jarvis moves to a backup model at once and skips the busy one for a minute. |
| **Never forgets a conversation** | Every message is saved to a local SQLite database. Reopen the app and the chat is still there; ask about something from last week and Jarvis searches its past conversations. Daily backups. |
| **Key setup in a popup** | On first open Jarvis asks for your Google API key, checks it with Google, and saves it to `.env`. |
| **Hands-free voice** | Wake word ("Jarvis, …"), spoken replies, and **barge-in**: start talking and it stops speaking. Runs in any Chromium browser, no audio drivers. |
| **Sees your screen** | One click shares a screen or window; each question sends the current frame to Gemini ("what's this error?"). Paste or drop images too. |
| **Long-term memory** | Hybrid search (SQLite FTS5 BM25 + vector similarity, fused with Reciprocal Rank Fusion), near-duplicate merging, and relevant facts injected into every request. |
| **Permission gate** | Every tool has a risk tier (safe / confirm / danger). Risky calls pause for a human: *Allow once*, *Allow for this session* or *Deny*, from the HUD or the terminal. |
| **28 tools + plugins** | Time, maths, units, weather, web search, page reader, Wikipedia, files, shell, Python, system telemetry, apps, reminders, routines, conversation search… Drop a `.py` in `plugins/` to add more. |
| **Self-healing builder** | `build_project` has the model write a project *with tests*, runs them in a sandbox, feeds failures back, and repeats until green. |
| **Proactive routines** | "Every day at 8am brief me on the weather": Jarvis wakes itself up and runs the request through the agent. |
| **MCP server** | `jarvis mcp` exposes the tools to Claude Desktop, Claude Code or any MCP client, sharing the same memory. |
| **Works offline** | No API key, or Gemini unreachable? A deterministic intent router answers the common requests in microseconds instead of failing. |
| **Observable** | Every run and tool call is traced (inputs, decision, latency, tokens), browsable at `/api/runs`, with Prometheus metrics at `/metrics`. |

The HUD is a three-column dashboard: a live orb with a large word for what Jarvis is doing
(*ready*, *listening*, *thinking*, *speaking*), the conversation in the middle with a divider for
each day, and an activity rail that shows each tool call and the model's reasoning as it happens.
Icons are SVG line icons throughout. It works down to phone width.

## Results

All numbers are reproducible from this repo (`make eval`, `make bench`).

**Offline brain (intent router)**, measured with `python evals/run_eval.py`:

| Split | Utterances | Tool accuracy | Exact arguments | Latency |
|---|---|---|---|---|
| Held-out (written before tuning) | 42 | **95.2%** on first run | 100% (15/15) | ~12 µs / route |
| Dev (used while building) | 75 | 100% | 100% (28/28) | ~12 µs / route |

The two held-out misses (a CPU-heavy-processes phrasing and a two-part request) were fixed afterwards,
so the held-out set now reads 100% (the CPU phrasing was fixed after a live demo run); 95.2% is the honest number.

**Memory retrieval** (hashing embedder, no model download):

| Split | Questions / facts | Hit@1 | Hit@3 | MRR |
|---|---|---|---|---|
| Held-out | 20 / 15 | 100% | 100% | 1.000 |
| Dev | 40 / 30 | 90.0% | 95.0% | 0.921 |

Remaining dev misses are true synonym gaps ("do I eat meat" vs "vegetarian", "mum" vs "mother"),
which a neural embedder would close; the `Embedder` protocol makes that a drop-in swap.

**Load test** (`bench/load_test.py`, one uvicorn worker, 4 vCPU, offline brain):

| Scenario | Volume | Errors | Throughput | p50 | p95 | p99 |
|---|---|---|---|---|---|---|
| REST `/api/chat`, 50 concurrent | 2,000 requests | 0 | 567 req/s | 80 ms | 118 ms | 135 ms |
| WebSocket, 50 clients × 10 messages | 500 messages | 0 | 1,134 msg/s | 38 ms | 50 ms | 51 ms |

Server-side agent time stays at p50 0.4 ms / p95 0.8 ms; the rest is queueing in a single worker.
With the online brain, latency is dominated by the model: measured live, a Gemini 3.5 Flash-Lite
turn takes about 2 to 3.6 s, and a two-tool question ("time in Tokyo, and 17 × 23") about 7 s end
to end, including one automatic switch to a backup model. The previous default, Gemini 3.8 Flash,
was often overloaded and took 30 to 144 s.

**Memory at scale:** recall takes ~5.5 ms with 10,000 stored facts (an in-memory NumPy index
over the SQLite rows; the first version took minutes to insert 5,000 facts, which the worst-case
tests caught).

**Quality gates:** 334 tests, 93% line coverage, `ruff` + `mypy` clean, a GitHub Actions matrix for Linux and macOS across
Python 3.11 to 3.13, plus a Docker smoke test.

## Architecture

```mermaid
flowchart LR
    subgraph Clients
        APP["Desktop window<br/>Jarvis.py · jarvis app"]
        HUD["Web HUD<br/>voice · wake word · screen share"]
        CLI["Terminal<br/>jarvis chat"]
        MCPC["Claude Desktop / Code<br/>(MCP client)"]
    end

    APP --> HUD
    HUD <-- "WebSocket events" --> API
    CLI --> Agent
    MCPC <-- stdio --> MCP["MCP server"]

    subgraph Core["Jarvis core"]
        API["FastAPI<br/>REST · WS · /metrics<br/>auth · rate limit"] --> Agent
        Agent["Agent loop"] -->|online| LLM["Google Gemini (default)<br/>or Claude · streaming<br/>backup models · refusal fallback"]
        Agent -->|offline or outage| Router["Intent router"]
        Agent --> Gate{"Permission gate<br/>safe · confirm · danger"}
        Gate --> Tools["Tool registry<br/>28 built-ins + plugins"]
        MCP --> Tools
        Tools --> Sandbox["Workspace sandbox<br/>path jail · allow-list · rlimits"]
        Sched["Scheduler<br/>reminders · routines"] --> Agent
        Bus(("Event bus"))
        Agent -.-> Bus
        Gate -.-> Bus
        Sched -.-> Bus
        Bus -.-> API
    end

    Store[("SQLite<br/>facts + FTS5 · every conversation + FTS5<br/>reminders · traces · daily backups")]
    Agent --> Store
    Tools --> Store
    Sched --> Store
```

**How a request flows.** The HUD sends a chat over the WebSocket. The agent loads recent history,
recalls relevant facts and builds the turn (facts go in the user turn so the system prompt stays
cache-friendly). The model streams back text and thinking summaries, which are published on the event
bus and appear live in the HUD. When the model asks for tools, each call is validated against its
pydantic schema, passed through the permission gate (which may pause for a human), executed with a
timeout, logged to the trace store, and all results go back to the model in one message. Independent
calls run concurrently.

**Conversations are never lost.** Every message is written to `data/jarvis.db` on your computer
the moment it is sent. The app window, the browser and `jarvis chat` all share one conversation,
so closing the window or restarting picks up exactly where you left off, and the HUD shows the
earlier messages with a divider for each day. The last 30 messages go to the model with each
request; for anything older it calls `search_conversations`, a full-text search over every past
message. Once a day, on start, Jarvis also saves a copy of the database to `data/backups/` and keeps
the last 7 (`JARVIS_BACKUPS_TO_KEEP`).

### Design decisions

* **A manual tool loop, not the SDK tool runner**, because every call must stop at a human approval
  gate and be traced. Tool inputs stream eagerly and are validated by the same pydantic model that
  generated the schema, so an MCP client, the offline router and the LLM all hit one validation path.
* **Graceful degradation.** Recoverable failures (network, auth, rate limit, 5xx) before any tool has
  run hand the request to the offline brain instead of erroring. Refusals and `max_tokens`
  mid-tool-call are handled explicitly rather than running half-formed tool calls.
* **Speed over the biggest model.** A voice assistant has to answer in seconds, so the default is
  the fast Flash-Lite model. Gemini returns 429 or 503 when a model is busy; instead of waiting and
  retrying, Jarvis tries the next model in `JARVIS_FALLBACK_MODELS` straight away and remembers the
  busy one for 60 s. Gemini's thought signatures are swapped for the documented skip value when a
  turn moves between models, so a switch mid-conversation does not break the tool loop.
* **One conversation per computer.** Jarvis is a personal assistant, so the app window, the browser
  and the terminal all write to the same conversation in the database rather than one per tab.
* **The event bus is the seam.** The agent never knows who is watching. The HUD, CLI, metrics
  recorder and tests are all subscribers with bounded queues, so a slow client drops events instead
  of stalling the agent.
* **SQLite for everything.** One file, WAL mode, FTS5 for keyword search. Plenty for a personal
  assistant and trivially backed up.

## Worst-case testing

Beyond the happy path, `tests/test_worst_cases.py` (93 tests) and `bench/chaos.py` attack Jarvis
the way a hostile user, a confused model or a bad network would. The first pass found 15 real
bugs, all fixed and pinned by tests:

| Area | What was tried | What was wrong | Now |
|---|---|---|---|
| Shell sandbox | `cat /etc/passwd`, `find / …`, `find . -delete`, `python -c`, `git -c core.pager=…` | Allow-listed programs could read or delete outside the workspace | Every path argument is jailed to the workspace; dangerous flags are refused per program |
| Symlinks | A link in the workspace pointing at a secret file | `search_files` printed the secret's contents | Links that leave the workspace are skipped |
| Web | Redirect from a public URL to `169.254.169.254`, redirect loops, 5 MB pages, binaries | Redirects skipped the SSRF check | Every hop is re-checked, max 5 redirects, 2 MB cap, non-text refused |
| Permissions | One browser session approving another session's tool call | Any client could answer any approval | Approvals are scoped to their session |
| Model output | Broken tool JSON, invented tool names, 5,000-char names, `max_tokens` mid-call | Broken JSON still ran tools without required args | Never executed; reported back to the model |
| Inputs | Null bytes, 300-level paths, `1+1+…` × 50,000, `10**999 * 10**999`, `in 99999999999 days` | Crashes (recursion, overflow, `IsADirectoryError`) | Each returns a clear error |
| API | Non-JSON WebSocket frames, `[]`, unknown types, oversized bodies, bad session ids | A non-JSON frame killed the socket | Error frame, connection stays up; 413 for huge bodies |
| Metrics | A tool name containing `"} 1\nfake_metric{` | Could inject fake Prometheus series | Label values are sanitised |
| Floods | 500+ reminders from a runaway routine | Unbounded | Capped at 500 pending |
| Crashes | `kill -9` during live writes | Runs stuck as "running" forever | Marked `interrupted` on restart |
| Scale | 10,000 stored facts | O(n) Python loops: minutes per batch | NumPy index, ~5.5 ms recall |

**Chaos run** (`python bench/chaos.py`, real server process): 1,500 malformed requests
(random bytes, wrong types, path traversal, emoji floods), 60 hostile WebSocket clients sending
junk and disconnecting abruptly, then `kill -9` in the middle of 274 writes. Result: **0 5xx
responses, 0 tracebacks in the server log**, SQLite `integrity_check` ok, every fact and reminder
survived the restart, and the 8 in-flight runs were marked `interrupted`.

## Security model

Jarvis runs code and touches files, so safety is part of the design rather than an afterthought:

| Threat | Mitigation |
|---|---|
| Model does something destructive | Risk tiers + human approval; `JARVIS_APPROVAL_MODE=deny` for demos |
| Path traversal / symlink escape | Every path is resolved and must stay inside the workspace (tested with `../`, absolute paths and symlinks) |
| Shell injection | No shell: `create_subprocess_exec` with an allow-list; `;`, `&&`, `$(…)` are inert text |
| Shell escaping the workspace | Path arguments must resolve inside the workspace; `find -exec/-delete`, `python -c`, `git -c` and similar are refused |
| Runaway code | Subprocess timeouts, CPU / memory / file-size rlimits, scrubbed environment, `python -I` |
| Prompt injection from web pages | Tool output is framed as data in the system prompt; risky tools still need approval |
| SSRF via `fetch_page` | Private, loopback, link-local and metadata IPs are refused after DNS resolution, again on every redirect hop |
| Cross-session approval | A client can only answer approval requests raised in its own session |
| `javascript:` / `file:` URLs | `open_url` only opens validated http(s) hosts |
| Calculator abuse | AST whitelist, no `eval`, exponent and factorial bombs refused |
| Exposed API | Optional bearer token (constant-time compare), per-client rate limit, input and body size caps |

What it is *not*: `run_python` and `build_project` run code with your user's permissions (with
timeouts and resource limits, but no filesystem isolation). That is why they are danger-tier and
always need a human click; for real isolation run Jarvis in the Docker image.

## Quick start

**Easiest: double-click `Jarvis.py`.** On macOS it opens with Python Launcher (on Windows, with
`py`). The first run sets up `.venv` by itself; after that Jarvis opens straight into its own
app window and stops when you close the window. From a terminal, `jarvis app` does the same.
If port 8765 is taken it picks a free one, and if Jarvis is already running it reuses it.

**Your API key.** The first time Jarvis opens without a key, a popup asks for your Google Gemini
key (free at aistudio.google.com/apikey). Jarvis checks it with Google, saves it to `.env` as
`GOOGLE_API_KEY` (readable only by you) and switches online without a restart. A key Google rejects
is not saved. Choose *Not now* to stay offline; click the Online / Offline pill at the top to open
the popup again later. `.env` is in `.gitignore`, so the key never ends up in git.

The app window can't do voice input (that needs Chrome or Edge), so pressing the mic there opens
Jarvis in your browser instead. Everything else works in the window.

Manual setup:

```bash
git clone https://github.com/sujanyd/personal_AI- && cd personal_AI-
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev]"
cp .env.example .env            # optional: or paste your key into the popup the HUD shows on first open
jarvis app                      # its own window (needs the [desktop] extra: pip install -e ".[desktop]")
jarvis serve                    # or open http://127.0.0.1:8765 in Chrome or Edge
```

Other entry points:

```bash
jarvis chat                     # terminal chat with live tool calls and y/a/n approvals
jarvis ask "what's 15% of 2400" # one-shot
jarvis tools                    # list tools and their risk tiers
jarvis stats                    # latency percentiles and per-tool success rates
docker compose up --build       # containerised, data in a named volume
```

**Use Jarvis' tools from Claude Desktop.** Add this to `claude_desktop_config.json`:

```json
{
  "mcpServers": {
    "jarvis": { "command": "jarvis", "args": ["mcp"] }
  }
}
```

Only safe tools are exported unless you set `JARVIS_MCP_ALLOW_RISKY=1`, in which case risky tools carry
MCP's `destructiveHint` so the client confirms each call.

### Things to try

* "Jarvis, my sister's name is Ayesha." … later … "What's my sister called?"
* "What time is it in Tokyo, and what's 18% of 3,200?"
* Close the app, open it again, and ask "what did we talk about earlier?"
* "Every day at 8am give me a briefing with the weather and my reminders."
* Share your screen, open a stack trace, and ask "what's wrong here?"
* "Build a Python CLI that converts CSV to JSON, with tests." (watch the self-healing loop in the
  Operations panel)

## Write a plugin

```python
# plugins/dice.py
from pydantic import BaseModel, Field
from jarvis.tools.base import ToolResult, tool

class DiceArgs(BaseModel):
    count: int = Field(1, ge=1, le=20)

@tool("roll_dice", "Roll some dice")
async def roll_dice(args: DiceArgs, ctx) -> ToolResult:
    ...
```

The decorator derives the JSON schema from the model, so the tool is instantly available to the model,
the HUD, the CLI and MCP clients. Set `risk=Risk.CONFIRM` or `Risk.DANGER` to put it behind the gate.

## Configuration

All settings are environment variables (or `.env`); see [`.env.example`](.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `GOOGLE_API_KEY` | – | Enables the Gemini brain (get a key at aistudio.google.com); without it Jarvis runs offline. `GEMINI_API_KEY` works too |
| `JARVIS_PROVIDER` | `gemini` | `gemini` or `claude` |
| `JARVIS_MODEL` | `gemini-3.5-flash-lite` | Model id (fast, about 2 to 3 s a turn); e.g. `gemini-3.8-flash` for harder tasks. Defaults to `claude-opus-5-5` when the provider is `claude` |
| `JARVIS_FALLBACK_MODELS` | `["gemini-helium", "gemini-3.8-flash"]` | Tried in order when the main model is busy (JSON list; `[]` turns this off) |
| `ANTHROPIC_API_KEY` / `JARVIS_EFFORT` | – / `medium` | Only used with `JARVIS_PROVIDER=claude` |
| `JARVIS_APPROVAL_MODE` | `ask` | `ask`, `auto` (danger still asks) or `deny` |
| `JARVIS_API_TOKEN` | – | Require a bearer token for the API, WebSocket and HUD (`?token=`) |
| `JARVIS_RATE_LIMIT_PER_MIN` | `60` | Per-client chat limit (0 disables) |
| `JARVIS_DATA_DIR` | `data` | Where the database (`jarvis.db`) and its backups live |
| `JARVIS_CONVERSATION_ID` | `me` | The conversation every window shares; open `/?session=other` for a separate one |
| `JARVIS_BACKUPS_TO_KEEP` | `7` | Daily database copies kept in `data/backups/` |
| `JARVIS_WORKSPACE_DIR` | `data/workspace` | The only folder file and code tools can touch |
| `JARVIS_SHELL_ALLOWLIST` | `ls, git, python, …` | Programs `run_command` may start (JSON list) |

## Project layout

```
src/jarvis/
├── brain/        agent.py (tool loop) · llm.py (interface + Claude) · gemini.py (Gemini) · router.py (offline brain)
├── tools/        base.py (decorator, registry, plugins) + 8 tool modules
├── memory/       store.py (SQLite, FTS5, hybrid recall, traces) · embed.py
├── server/       app.py (REST, WebSocket, metrics) · static/ (HUD)
├── approvals.py  permission gate        scheduler.py  reminders + routines
├── events.py     async event bus        timeparse.py  "tomorrow at 9", "every 2 hours"
├── mcp_server.py MCP export             cli.py        jarvis app | serve | chat | ask | mcp
├── desktop.py    app window (pywebview) envfile.py    saves the API key to .env
Jarvis.py         double-click launcher: sets up .venv, then opens the app window
tests/            334 tests (fake Gemini and Claude APIs, fake HTTP, real subprocesses and SQLite)
evals/            routing + memory eval sets (dev and held-out) and runner
bench/            load test, chaos test and latest results
```

## Limitations and roadmap

* Voice uses the browser's Web Speech API, which works best in Chrome and Edge. The desktop window
  (Safari's engine on macOS) has no speech recognition, so its mic button opens the browser. A
  local Whisper pipeline would make voice work everywhere and keep it private.
* The hashing embedder misses pure synonyms; a small sentence-embedding model is the next step.
* Desktop control is limited to launching apps and URLs; deeper OS automation would need its own
  permission tier.
* Single-user by design. Multi-user would need accounts and per-user stores.

## License

MIT
