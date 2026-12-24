# Keel

An LLM-powered assistant for project managers and business analysts. Ingest notes, meeting transcripts, and project data — get insights, generate deliverables (PPT, Excel, Gantt charts, risk reports), and manage projects through conversation.

Built on [GenericAgent](https://github.com/lsdefine/GenericAgent) agentic patterns and [Karpathy LLM Wiki](https://x.com/karpathy/status/2015883857489522876) memory principles.

## Quick Start

```bash
# Start the API server
python3 api/server.py

# Open the desktop app (requires Tauri)
cd app && pnpm install && pnpm tauri dev

# Or use CLI directly
python3 scripts/chat.py example-alpha-launch
```

## Features

- **Conversational PM assistant** — ask questions about your projects, get grounded answers
- **Agentic tool use** — the chat endpoint runs the full agent loop with tool calling
- **PM tools** — log decisions, meetings, tasks, RAID items, generate status reports
- **Artifact generation** — PPT presentations, Excel reports, Gantt charts, risk matrices
- **Template support** — upload your company's PPT/Excel templates, agent fills them
- **Multi-project** — manage multiple projects, cross-project queries
- **Karpathy wiki memory** — provenance discipline, append-only logs, conflict resolution
- **User data directory** — projects and episodes stored in `~/Keel` (configurable), not in the repo
- **Multi-provider LLM** — Kiro ACP (auto-detect), Anthropic, OpenAI, echo fallback
- **Desktop app** — Tauri + React, plug-and-play for non-technical PMs
- **CLI scripts** — power-user fallback, automation-friendly
- **Scheduler** — auto-generate morning briefings and weekly reports

## MCP server

`python3 mcp_server.py` serves the PM tools over stdio (Kiro CLI), unchanged.

`python3 mcp_http.py` serves the same tools over Streamable HTTP at `/mcp` (for the MCP hub and ChatGPT):

```bash
KEEL_MCP_TOKEN=<at least 32 characters> KEEL_MCP_HOST=<bind address> KEEL_MCP_PORT=18735 python3 mcp_http.py
```

Every request needs `Authorization: Bearer <KEEL_MCP_TOKEN>` (401 otherwise; failed attempts are rate-limited).
The server refuses to start without a token. Run one process only. Optional `KEEL_MCP_ALLOWED_HOSTS` limits the
Host header. Keep it on loopback or a private network (for example Tailscale); do not publish it to the internet.

## Data Directory

Keel stores user data (projects, episodes, access stats) outside the repo:

- **Default**: `~/Keel`
- **Override**: set `KEEL_DATA_DIR` env var or configure via the Settings page
- **Config**: `~/.config/keel/config.json`

On first run, the desktop app shows a setup wizard to choose the data folder.

## Repository Layout

```
core/           Runtime kernel (loop, handler, memory, LLM clients)
tools/          PM tools + artifact generation
api/            FastAPI local HTTP server (port 8457)
app/            Tauri desktop app (React + Tailwind)
scripts/        CLI scripts (chat, ingest, generate, briefing)
steering/       System prompts, constitution, tool schema
memory/         Bundled reference memory (read-only)
projects/       Template + example project (copied to user data dir)
templates/      PPT/Excel templates
scheduled/      Scheduler configs + engine
agents/         Role-specific steering files
evals/          Smoke tests
```

## CLI Scripts

```bash
python3 scripts/chat.py [project-slug]              # Interactive chat
python3 scripts/ingest_note.py <slug> <file-or-text> # Ingest content
python3 scripts/generate_artifact.py <slug> ppt      # Generate PPT
python3 scripts/generate_artifact.py <slug> gantt     # Generate Gantt
python3 scripts/run_briefing.py <slug>               # Status briefing
python3 scripts/validate_repo.py                     # Validate structure
```

## LLM Providers

Detected automatically in priority order:
1. **Kiro ACP** — uses your Kiro OAuth login via `kiro-cli acp`
2. **Anthropic** — set `ANTHROPIC_API_KEY`
3. **OpenAI** — set `OPENAI_API_KEY`
4. **Echo** — test fallback (always available)

All four come from `fei2-agent-core` (0.5 or later). Kiro never runs its own tools, and the `kiro-cli`
process starts with a scrubbed environment: API keys, tokens and other secret-looking variables are not passed to it.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the full system diagram.

## Tests

```bash
PYTHONPATH="." python3 -m pytest evals/smoke/ -v
```

## License

MIT
