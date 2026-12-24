# Architecture

Keel — a file-steered LLM system for project managers.

## Layers

```
┌─────────────────────────────────────────────────────┐
│  Desktop App (Tauri + React)  │  CLI Scripts        │
│  app/                         │  scripts/           │
└──────────────┬────────────────┴──────┬──────────────┘
               │                       │
         ┌─────▼───────────────────────▼─────┐
         │  Local HTTP API (FastAPI)          │
         │  api/server.py — port 8457        │
         └──────────────┬────────────────────┘
                        │
         ┌──────────────▼────────────────────┐
         │  Core Kernel                       │
         │  core/runtime.py  — task queue     │
         │  core/handler.py  — tool dispatch  │
         │  core/agent_loop.py — loop engine  │
         │  core/llm_client.py — providers    │
         │  core/memory.py   — layered memory │
         └──────────────┬────────────────────┘
                        │
         ┌──────────────▼────────────────────┐
         │  Tools                             │
         │  tools/pm_tools.py    — PM domain  │
         │  tools/artifacts.py   — PPT/Excel  │
         │  tools/file_ops.py    — file I/O   │
         │  tools/code_run.py    — exec code  │
         └──────────────┬────────────────────┘
                        │
         ┌──────────────▼────────────────────┐
         │  Filesystem (source of truth)      │
         │  projects/<slug>/  — project data  │
         │  memory/           — wiki + layers │
         │  templates/        — PPT/Excel     │
         │  steering/         — system prompts│
         └────────────────────────────────────┘
```

## LLM Providers

Priority order in `load_clients_from_env()`:
1. **Kiro ACP** — auto-detects `kiro-cli` on PATH, JSON-RPC over stdin/stdout (`fei2_agent_core.llm.KiroAcpProvider`)
2. **Anthropic** — `ANTHROPIC_API_KEY` env var
3. **OpenAI** — `OPENAI_API_KEY` env var
4. **EchoBackend** — test fallback (always present)

All four run on the shared `fei2_agent_core.llm` providers (fei2-agent-core 0.5+). The core Kiro ACP
provider was ported from Keel's former `core/kiro_acp.py`. Kiro never runs its own tools (they would skip the approval gate):
it starts without `--trust-all-tools`, with `--trust-tools=` and a tool-less `keel-locked` agent in a private temp
cwd, rejects every `session/request_permission`, refuses any other agent request, and aborts the call on any
tool-call notification. The `kiro-cli` child gets a scrubbed environment (no API keys or other host secrets). The `*Backend` classes in
`core/llm_client.py` only adapt Keel's message/tool shape onto a provider.
The replayed tool conversation is bounded per call by a token estimate (CJK characters ~1 token each, other
text ~4 characters per token), system prompt and tool schemas included. Default 80,000 tokens, sized for
128k-context models; `KEEL_CONTEXT_BUDGET_TOKENS` or `context_budget_tokens` in the config override it
(the older `KEEL_CONTEXT_BUDGET_CHARS` / `context_budget_chars` still apply as an extra cap in characters).
Old tool output is shrunk first, then the oldest assistant/result pairs are dropped whole, so
tool_use/tool_result pairing stays valid. The first user turn and the latest pair are always kept.

## Roles

`agents/*.md` are loaded by `core/roles.py` into `fei2_agent_core.RoleSpec` (id = file stem,
title = first heading, mission = first paragraph); the file body is the role text. The runtime
appends the active role's text to the system prompt after `steering/SYSTEM.md`. `orchestrator`
is the default; `/role <name>` switches it for the session.

## Approval

`core/approval.py` routes every tool call through `fei2_agent_core.decide_approval` (tiers `auto` /
`notify_after` / `approve_before`). A call that needs approval does not run: it is parked, the loop
stops with Keel's `ask_user` interruption; `/pending` shows the full payload and `/approve <id>` lets the
next task run exactly that call once. Keel's own code and config are never a notify-after write target.
The tier of each tool and the config keys are in `steering/policies.md`.

## Local API access

Every route of `api/server.py` needs `Authorization: Bearer <token>`, the per-install random token in
`~/.config/keel/api_token` (mode 0600, created on first start; `KEEL_API_TOKEN` overrides it). CORS allows
only the desktop app (`tauri://localhost`, `http(s)://tauri.localhost`) and the dev UI
(`http://localhost:1420`); add more with `KEEL_API_CORS_ORIGINS`. The desktop app reads the token via its
`api_token` command; for `pnpm dev` in a browser run
`VITE_KEEL_API_TOKEN=$(cat ~/.config/keel/api_token) pnpm dev`. The CLI/TUI use the runtime directly.

## Cost and evidence

Under `<data dir>/events/` (append-only JSONL, created on first use):

- `cost.jsonl` — one `fei2_agent_core.CostEvent` per model call, priced with the core's table
  (`core/telemetry.py`, `JsonlCostSink`, idempotent by key). `/status` shows the session's calls,
  tokens and cost. A call whose provider reports no usage (Kiro ACP) is recorded with unit `usage-unreported`
  (units/amount 0 only because unknown) and `/status` shows it as unknown, not as $0; the echo backend is free.
- `evidence.jsonl` — one `EvidenceEvent` per tool outcome (`tool.<name>`, project, pass / fail /
  inconclusive for held or interrupted calls, actor `keel-agent:<role>`).

## Memory Architecture (Karpathy LLM Wiki)

```
memory/
├── L0_meta/          — memory management SOP
├── L1_insight/       — fixed structure, insight index
├── L2_facts/         — global facts
├── L3_sops/          — 11 PM-domain SOPs
├── L4_episodes/      — session log (JSONL)
├── wiki/             — compiled knowledge pages
│   ├── index.md      — content-oriented catalog
│   ├── log.md        — append-only operation log
│   ├── _health.md    — system health checks
│   └── _guardrails.md— accumulated constraints
└── schema/           — governance policies
    ├── authority-policy.md
    ├── conflict-policy.md
    └── freshness-policy.md
```

### Memory behind the core interface

`core/memory_store.py` implements `fei2_agent_core.MemoryStore` over these same files; the layout and
layer content are unchanged and the memory tools (`search_memory`, `get_global_memory`,
`append_episode`) still work as before. Global scope (`WORKSPACE`/`global`) = L0–L3, the wiki and
project-less episodes; project scope (`PROJECT`/`<slug>`) = that project's episodes and `projects/<slug>/`
text files. Layer and project files are read-only records; `put` appends one episode line (with the
record's scope, provenance, visibility and idempotency key under `record`) and never edits a layer file.
`Runtime.memory` holds the store.

## PM Tools

| Tool | Purpose | Output |
|------|---------|--------|
| `log_decision` | ADR-style entry | `projects/<slug>/decisions.md` |
| `log_meeting` | Meeting note | `projects/<slug>/meetings/<date>.md` |
| `update_tasks` | Task ops | `projects/<slug>/tasks.md` |
| `status_report` | Status digest | `projects/<slug>/deliverables/status_YYYYMMDD.md` |
| `raid_review` | RAID table | `projects/<slug>/raid.md` |

## Artifact Generation

| Artifact | Library | Output |
|----------|---------|--------|
| PPT | `python-pptx` | `.pptx` (template-based) |
| Excel | `openpyxl` | `.xlsx` (template-based) |
| Gantt | `plotly` + `openpyxl` | `.html` (interactive) + `.xlsx` |
| Risk Matrix | `openpyxl` | `.xlsx` (color-coded) |

Templates live in `templates/{ppt,xlsx}/`. PM uploads via app UI or drops files directly.

## Desktop App

Tauri (Rust shell) + React + Tailwind CSS + Vite. Six screens: Dashboard, Chat, Projects, Artifacts, Memory, Settings. Design system: teal primary (#0D9488), Fira Sans/Code fonts.

## CLI Scripts

| Script | Purpose |
|--------|---------|
| `scripts/chat.py [slug]` | Interactive REPL |
| `scripts/ingest_note.py <slug> <file-or-text>` | Ingest content |
| `scripts/generate_artifact.py <slug> <type>` | Generate PPT/Excel/Gantt/risk |
| `scripts/run_briefing.py <slug>` | Status briefing |
| `scripts/validate_repo.py` | Structure validation |

## Scheduler

`scheduled/scheduler.py` reads `scheduled/*.json` configs and runs tasks on schedule. Supports `--once` for single run or continuous mode for background operation.
