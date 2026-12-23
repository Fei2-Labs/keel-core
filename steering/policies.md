# Policies

## Source trust order

1. User instructions in the current session
2. Verified local files and successful tool output
3. Durable memory already written in this repo
4. External references

## Write discipline

- Patch existing durable files when possible.
- Prefer append-only logs for operational history.
- Do not treat inferred claims as verified facts.

## Governance

- Ask before destructive actions.
- Escalate after repeated failures.
- Keep raw sources immutable.

## Approval tiers (enforced)

Every tool call is checked by `core/approval.py` through `fei2_agent_core.decide_approval` before it runs.

| Tier | What happens | Tools |
|------|--------------|-------|
| `auto` | runs | `file_read`, `search_memory`, `list_projects`, `list_skills`, `list_mcp_servers`, `activate_skill`, `update_working_checkpoint`, `start_long_term_update`, `ask_user` |
| `notify_after` | runs, then is listed at the end of the reply ("Actions taken without asking first") | inside the data dir: `file_write`, `file_patch`, `new_project`, `onboard_project`, `log_decision`, `log_meeting`, `update_tasks`, `status_report`, `raid_review`, `generate_ppt`, `generate_excel`, `generate_gantt`, `generate_risk_matrix`, `create_skill`, `delete_skill`; always: `spawn_subagent` (its own actions are gated in its process) |
| `approve_before` | does **not** run; Keel asks via `ask_user` and waits for `/approve` or `/deny` | `code_run` (python / shell / powershell, always); any write tool whose target is outside the data dir (or escapes it via `..` or a symlink); every MCP tool (`mcp__*`); any tool without a rule (fails closed) |

- The data dir is `~/Keel` (or `KEEL_DATA_DIR` / `data_dir` in the config). Add more trusted write locations with `approval.write_roots`.
- `/approve` allows exactly the held action (same tool and same code / path / content) once, for the next task only. A changed request needs a new approval.
- Config (`~/.config/keel/config.json`), all keys optional:

  ```json
  {"approval": {
    "thresholds": {"auto_max_cost": 0, "notify_max_cost": 0},
    "tiers": {"log_meeting": "auto"},
    "write_roots": ["~/Documents/pm"]
  }}
  ```

  `thresholds` are the per-action estimated-cost ceilings (USD) for the `auto` and `notify_after` tiers; Keel's built-in tools estimate 0, so they only bite for tools that declare a cost. `tiers` overrides a tool's tier outright (`auto`, `notify_after`, `approve_before`); an unrecognised value fails closed to approval.
