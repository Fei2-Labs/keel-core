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
1. **Kiro ACP** — auto-detects `kiro-cli` on PATH, JSON-RPC over stdin/stdout (`core/kiro_acp.py`)
2. **Anthropic** — `ANTHROPIC_API_KEY` env var
3. **OpenAI** — `OPENAI_API_KEY` env var
4. **EchoBackend** — test fallback (always present)

Anthropic, OpenAI and Echo run on the shared `fei2_agent_core.llm` providers. Kiro ACP has no
core equivalent, so Keel keeps it as an `LLMProvider` of its own. The `*Backend` classes in
`core/llm_client.py` only adapt Keel's message/tool shape onto a provider.
The replayed tool conversation is bounded per call (default 300k chars; `KEEL_CONTEXT_BUDGET_CHARS` or
`context_budget_chars` in the config): old tool output is shrunk first, then the oldest assistant/result
pairs are dropped whole, so tool_use/tool_result pairing stays valid. The first user turn and the latest
pair are always kept.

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
