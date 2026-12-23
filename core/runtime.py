"""Runtime container and CLI entrypoint."""
# TODO: split runtime.py into smaller modules (prompt-building, queue-loop, cli).
from __future__ import annotations

import argparse
import json
import queue
import re
import subprocess
import sys
import threading
import uuid
from datetime import datetime
from pathlib import Path

_SLASH_HELP = """Slash commands:
  /clear [--keep-working]   Drop history (and working slots unless --keep-working).
  /compact [hint]           Summarize history with the current LLM. Hint steers the digest.
  /rewind [N]               Drop the last N history lines (default 1).
  /save <name>              Persist {history, working} to memory/sessions/<name>.json.
  /resume <name>            Load a saved session into the current runtime.
  /sessions                 List saved sessions.
  /working                  Show current working memory slots.
  /llms / /llm N            List or switch LLM clients.
  /status                   Show the session's role, LLM, model calls and cost.
  /pending                  Show the full payload of every action held for approval.
  /approve <id>             Allow the held action with that id, once.
  /deny [id]                Drop one (or all) held actions.
  /role [name]              List roles or select the active one (default: orchestrator).
  /tools                    Show available tool schemas.
  /mcp                      Show MCP server status.
  /models                   Show/set model routing by tier.
  /help                     This message."""

from .agent_loop import agent_runner_loop
from .approval import build_gate
from .config import get_model_routing, set_model_routing
from .crystallize import should_crystallize, crystallize, match_skill_for_query
from .handler import HarnessHandler
from .llm_client import load_clients_from_env, make_client_for_model
from .memory import DATA_ROOT, ROOT, append_episode, get_global_memory
from .roles import DEFAULT_ROLE, load_roles, role_prompt_section
from .mcp_client import McpManager
from .sessions import (
    compact_history,
    list_sessions,
    load_session,
    rewind,
    save_session,
)
from .skills import skills_prompt_section
from .memory_store import default_store
from .telemetry import CostRecorder, EvidenceRecorder, JsonlCostSink, JsonlEvidenceLog
from .tools_registry import load_tools_schema, summarize_tools


SCRIPT_DIR = ROOT
APPROVER_SOURCES = {"user", "api"}  # a person at the CLI/TUI or in the (authenticated) desktop app


def _read_if_exists(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _trellis_prompt_context() -> str:
    trellis = ROOT / ".trellis"
    if not trellis.exists():
        return ""
    parts: list[str] = []
    workflow = _read_if_exists(trellis / "workflow.md").strip()
    if workflow:
        parts.append("## Trellis Workflow\n" + workflow)
    for rel, title in [
        ("spec/frontend/index.md", "Trellis Frontend Spec"),
        ("spec/backend/index.md", "Trellis Backend Spec"),
        ("spec/guides/index.md", "Trellis Guides"),
    ]:
        body = _read_if_exists(trellis / rel).strip()
        if body:
            parts.append(f"## {title}\n{body}")
    return "\n\n".join(parts)


def get_system_prompt(role_id: str = DEFAULT_ROLE) -> str:
    system_md = _read_if_exists(ROOT / "steering" / "SYSTEM.md")
    constitution_md = _read_if_exists(ROOT / "steering" / "CONSTITUTION.md")
    agents_md = _read_if_exists(ROOT / "steering" / "AGENTS.md")
    trellis_md = _trellis_prompt_context()
    parts = [system_md.strip()]
    role_md = role_prompt_section(role_id)
    if role_md:
        parts.append(role_md)
    if constitution_md:
        parts.append("\n## Constitution\n" + constitution_md.strip())
    if agents_md:
        parts.append("\n## Repo Steering\n" + agents_md.strip())
    if trellis_md:
        parts.append("\n" + trellis_md)
    parts.append(get_global_memory())
    skills_section = skills_prompt_section()
    if skills_section:
        parts.append(skills_section)
    return "\n".join(parts)


_REFLECTION_PROMPT = """Rate this task 1-10 for importance (would a future session benefit from knowing this?).
One short paragraph: what went well, what was inefficient, what you'd do differently.
Format: IMPORTANCE: <number>\n<paragraph>"""


def _generate_reflection(client, query: str, response_summary: str, outcome: str, tools: list, errors: list) -> tuple[str, int]:
    """Generate a brief self-reflection on the completed task. Returns (reflection_text, importance)."""
    try:
        context = f"Task: {query[:200]}\nOutcome: {outcome}\nTools: {', '.join(tools[:10]) or 'none'}\nErrors: {', '.join(errors[:5]) or 'none'}\nResponse excerpt: {response_summary[:200]}"
        messages = [
            {"role": "system", "content": "You are a concise self-evaluator. Respond ONLY with the requested format."},
            {"role": "user", "content": context + "\n\n" + _REFLECTION_PROMPT},
        ]
        parts = []
        for chunk in client.chat(messages=messages):
            if isinstance(chunk, str):
                parts.append(chunk)
        text = "".join(parts).strip()
        # Parse importance score
        importance = 5  # default
        for line in text.splitlines():
            if line.strip().upper().startswith("IMPORTANCE:"):
                try:
                    importance = int("".join(c for c in line.split(":", 1)[1] if c.isdigit())[:2])
                    importance = max(1, min(10, importance))
                except (ValueError, IndexError):
                    pass
                break
        # Strip the IMPORTANCE line from the reflection text
        reflection = "\n".join(l for l in text.splitlines() if not l.strip().upper().startswith("IMPORTANCE:")).strip()
        return reflection[:500], importance
    except Exception:
        return "", 5


class Runtime:
    def __init__(self):
        self.lock = threading.Lock()
        self.task_dir: Path | None = None
        self.history: list[str] = []
        self.task_queue: queue.Queue = queue.Queue()
        self.is_running = False
        self.stop_sig = False
        self.llm_no = 0
        self.role_id = DEFAULT_ROLE
        self.gate = build_gate()
        self.inc_out = False
        self.handler: HarnessHandler | None = None
        self.verbose = True
        self.tools_schema = load_tools_schema()
        self.memory = default_store()
        self.session_id = f"{datetime.now():%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:4]}"
        self.cost = CostRecorder(JsonlCostSink(DATA_ROOT / "events" / "cost.jsonl"), self.session_id)
        self.evidence = EvidenceRecorder(JsonlEvidenceLog(DATA_ROOT / "events" / "evidence.jsonl"), self.session_id)
        self.llm_clients = load_clients_from_env()
        for client in self.llm_clients:
            client.on_call = self.cost
        self.client = self.llm_clients[0]
        self.mcp_manager = McpManager()
        self._init_mcp()
        # Working memory carried across tasks; applied when a new handler is
        # constructed in run_forever. /resume seeds this so a freshly loaded
        # session takes effect on the next user query.
        self._working_carryover: dict = {}
        self._tier_clients: dict = {}  # tier -> cached client

    def _init_mcp(self):
        try:
            self.mcp_manager.load_from_config()
            mcp_tools = self.mcp_manager.get_all_tools()
            if mcp_tools:
                self.tools_schema = self.tools_schema + mcp_tools
        except Exception:
            pass

    def next_llm(self, number: int = -1):
        number = (self.llm_no + 1 if number < 0 else number) % len(self.llm_clients)
        self.client = self.llm_clients[number]
        self.llm_no = number
        self.client.last_tools = ""

    def list_llms(self):
        return [(index, type(client.backend).__name__ + "/" + getattr(client.backend, "model", "unknown"), index == self.llm_no) for index, client in enumerate(self.llm_clients)]

    def get_client_for_tier(self, tier: str):
        """Return a client for the given tier, falling back to the default."""
        routing = get_model_routing()
        model = routing.get(tier)
        if not model:
            return self.client
        if tier not in self._tier_clients:
            c = make_client_for_model(model)
            if c:
                c.on_call = self.cost
                self._tier_clients[tier] = c
        return self._tier_clients.get(tier, self.client)

    def put_task(self, query: str, source: str = "user", images=None) -> queue.Queue:
        output_queue: queue.Queue = queue.Queue()
        self.task_queue.put({"query": query, "source": source, "images": images or [], "output": output_queue})
        return output_queue

    def abort(self):
        if not self.is_running:
            return
        self.stop_sig = True
        if self.handler:
            self.handler.code_stop_signal.append(1)

    def _current_working(self) -> dict:
        if self.handler:
            return self.handler.working
        return self._working_carryover

    def _apply_working(self, working: dict) -> None:
        """Replace working state both on the live handler (if any) and the carryover."""
        cleaned = {key: value for key, value in working.items() if not key.startswith("_")}
        if self.handler is not None:
            self.handler.working.clear()
            self.handler.working.update(cleaned)
        self._working_carryover = dict(cleaned)

    def _handle_slash(self, raw: str, output_queue: queue.Queue, source: str = "user") -> str | None:
        if not raw.startswith("/"):
            return raw
        text = raw.strip()
        if text == "/llms":
            output_queue.put({"done": json.dumps(self.list_llms(), ensure_ascii=False, indent=2), "source": "system"})
            return None
        if text == "/tools":
            output_queue.put({"done": summarize_tools(self.tools_schema), "source": "system"})
            return None
        if text == "/mcp":
            lines = ["MCP Server Status:", ""]
            for name, conn in self.mcp_manager.connections.items():
                if conn.alive:
                    lines.append(f"  ✓ {name} ({len(conn.tools)} tools)")
                else:
                    lines.append(f"  ✗ {name} (disconnected)")
            for name, reason in self.mcp_manager.failed.items():
                lines.append(f"  ✗ {name} ({reason})")
            if not self.mcp_manager.connections and not self.mcp_manager.failed:
                lines.append("  (no MCP servers configured)")
            output_queue.put({"done": "\n".join(lines), "source": "system"})
            return None
        match = re.match(r"/llm\s+(\d+)", text)
        if match:
            self.next_llm(int(match.group(1)))
            output_queue.put({"done": f"Switched to LLM #{self.llm_no}", "source": "system"})
            return None

        if text == "/role" or text.startswith("/role "):
            roles = load_roles()
            wanted = text[len("/role"):].strip()
            if not wanted:
                lines = ["Roles (* = active):"]
                lines += [f"  {'*' if rid == self.role_id else ' '} {rid:<16} {role.spec.mission[:70]}" for rid, role in roles.items()]
                output_queue.put({"done": "\n".join(lines), "source": "system"})
            elif wanted not in roles:
                output_queue.put({"done": f"Unknown role '{wanted}'. Available: {', '.join(roles) or '(none)'}", "source": "system"})
            else:
                self.role_id = wanted
                output_queue.put({"done": f"Active role: {wanted} (applies from the next message)", "source": "system"})
            return None

        if text == "/pending":
            held = list(self.gate.pending.values())
            body = "\n\n".join(h.describe() for h in held) if held else "Nothing is waiting for approval."
            output_queue.put({"done": body, "source": "system"})
            return None

        if text == "/approve" or text.startswith("/approve "):
            ids = text.split()[1:]
            if source not in APPROVER_SOURCES:
                output_queue.put({"done": f"/approve is not accepted from '{source}'; a person must approve it.", "source": "system"})
                return None
            if not self.gate.pending:
                output_queue.put({"done": "Nothing is waiting for approval.", "source": "system"})
                return None
            if not ids:
                waiting = ", ".join(h.id for h in self.gate.pending.values())
                output_queue.put({"done": f"Say which action: /approve <id> (waiting: {waiting}). /pending shows what each one would do.", "source": "system"})
                return None
            approved, unknown = self.gate.approve(ids)
            if unknown:
                output_queue.put({"done": f"No held action with id {', '.join(unknown)}. Nothing was approved." if not approved else f"Unknown id(s) ignored: {', '.join(unknown)}.", "source": "system"})
            if not approved:
                return None
            steps = "\n\n".join(h.retry for h in approved)
            return "[System] The user approved the held action(s). Perform exactly the following now, then continue the original task:\n\n" + steps

        if text == "/deny" or text.startswith("/deny "):
            count = self.gate.deny(text.split()[1:])
            output_queue.put({"done": f"Dropped {count} held action(s)." if count else "Nothing is waiting for approval.", "source": "system"})
            return None

        if text == "/status":
            cost = self.cost
            lines = [
                f"Session {self.session_id}",
                f"Role: {self.role_id}   LLM: {type(self.client.backend).__name__}/{getattr(self.client.backend, 'model', 'unknown')}",
                f"Model calls: {cost.calls}   Tokens: {cost.tokens:,}   Cost: ${cost.total:.4f}",
            ]
            if cost.unknown_calls:
                lines[-1] += f"  (+ {cost.unknown_calls} call(s) of unknown cost)"
                lines.append(f"Unknown: {cost.unknown_calls} call(s) reported no usage (e.g. Kiro ACP), so the cost above covers only the calls that did.")
            output_queue.put({"done": "\n".join(lines), "source": "system"})
            return None

        if text == "/working":
            output_queue.put({"done": json.dumps(self._current_working(), ensure_ascii=False, indent=2), "source": "system"})
            return None

        if text == "/models":
            routing = get_model_routing()
            lines = ["Model routing (tier -> model):"]
            for tier, model in sorted(routing.items()):
                lines.append(f"  {tier}: {model or '(default)'}")
            lines.append("")
            lines.append("Usage: /models <tier> <model>  - set tier model")
            lines.append("       /models <tier> clear    - reset to default")
            output_queue.put({"done": "\n".join(lines), "source": "system"})
            return None

        models_match = re.match(r"/models\s+(\w+)\s+(.+)", text)
        if models_match:
            tier, model = models_match.group(1), models_match.group(2).strip()
            if model == "clear":
                model = None
            self._tier_clients.pop(tier, None)
            routing = set_model_routing(tier, model)
            label = model or "(default)"
            output_queue.put({"done": f"Set {tier} -> {label}", "source": "system"})
            return None

        if text == "/sessions":
            output_queue.put({"done": json.dumps(list_sessions(), ensure_ascii=False, indent=2), "source": "system"})
            return None

        if text.startswith("/clear"):
            keep_working = "--keep-working" in text
            self.history.clear()
            if not keep_working:
                self._apply_working({})
            note = "history cleared" + (" (working preserved)" if keep_working else " + working cleared")
            output_queue.put({"done": note, "source": "system"})
            return None

        match = re.match(r"/rewind(?:\s+(\d+))?\s*$", text)
        if match:
            count = int(match.group(1) or "1")
            before = len(self.history)
            self.history = rewind(self.history, count)
            output_queue.put({
                "done": f"Rewound {before - len(self.history)} entries (history now {len(self.history)} lines).",
                "source": "system",
            })
            return None

        match = re.match(r"/compact(?:\s+(.*))?\s*$", text)
        if match:
            hint = (match.group(1) or "").strip()
            if not self.history:
                output_queue.put({"done": "Nothing to compact.", "source": "system"})
                return None
            try:
                summary = compact_history(self.client, self.history, hint=hint)
            except Exception as exc:
                output_queue.put({"done": f"[Error] /compact failed: {exc}", "source": "system"})
                return None
            stamp = datetime.now().strftime("%Y%m%dT%H%M%S")
            self.history = [f"[Compacted @{stamp}] {summary}"]
            if self.handler:
                self.handler.history_info = self.history
                self.handler.working["_compact_advised"] = False
            output_queue.put({"done": f"Compacted into {len(self.history[0])} chars.\n\n{self.history[0]}", "source": "system"})
            return None

        match = re.match(r"/save\s+(\S+)\s*$", text)
        if match:
            name = match.group(1)
            try:
                path = save_session(name, self.history, self._current_working())
            except Exception as exc:
                output_queue.put({"done": f"[Error] /save failed: {exc}", "source": "system"})
                return None
            output_queue.put({"done": f"Saved session → {path}", "source": "system"})
            return None

        match = re.match(r"/resume\s+(\S+)\s*$", text)
        if match:
            name = match.group(1)
            try:
                data = load_session(name)
            except FileNotFoundError as exc:
                output_queue.put({"done": f"[Error] {exc}", "source": "system"})
                return None
            self.history = list(data["history"])
            if self.handler:
                self.handler.history_info = self.history
            self._apply_working(data["working"])
            output_queue.put({
                "done": f"Resumed '{name}' (saved {data['saved_at']}): {len(self.history)} history lines, {len(data['working'])} working slots.",
                "source": "system",
            })
            return None

        if text in ("/help", "/?"):
            output_queue.put({"done": _SLASH_HELP, "source": "system"})
            return None
        return raw

    def run_forever(self):
        while True:
            task = self.task_queue.get()
            raw_query = self._handle_slash(task["query"], task["output"], task["source"])
            if raw_query is None:
                self.task_queue.task_done()
                continue
            source = task["source"]
            output_queue = task["output"]
            self.is_running = True
            self.gate.start_task()
            self.history.append(f"[USER] {raw_query.replace(chr(10), ' ')[:200]}")
            system_prompt = get_system_prompt(self.role_id) + getattr(self.client.backend, "extra_sys_prompt", "")
            # Recall crystallized skills that match this query
            recalled_skill = match_skill_for_query(raw_query)
            if recalled_skill:
                system_prompt += f"\n\n## Recalled Skill (use this workflow)\n\n{recalled_skill}"
            handler = HarnessHandler(self, history=self.history, cwd=ROOT / "temp")
            # Carry working memory across tasks: live handler wins over the
            # carryover snapshot, but /resume seeds carryover before the next
            # query so a freshly loaded session still takes effect.
            for key, value in self._working_carryover.items():
                handler.working.setdefault(key, value)
            if self.handler:
                for key, value in self.handler.working.items():
                    if not key.startswith("_"):
                        handler.working[key] = value
            self.handler = handler
            gen = agent_runner_loop(self.client, system_prompt, raw_query, handler, self.tools_schema, max_turns=70, verbose=self.verbose)
            full = ""
            last = 0
            outcome = "success"
            try:
                for chunk in gen:
                    if self.stop_sig:
                        outcome = "abandoned"
                        break
                    full += chunk
                    if len(full) - last > 50 or "LLM Running" in chunk:
                        output_queue.put({"next": full[last:] if self.inc_out else full, "source": source})
                        last = len(full)
                if self.inc_out and last < len(full):
                    output_queue.put({"next": full[last:], "source": source})
                output_queue.put({"done": full + handler.status_footer(), "source": source})
                self.history = handler.history_info
                if handler.errors:
                    outcome = "partial" if handler.tools_used else "failure"
                reflection, importance = _generate_reflection(
                    self.client, raw_query, full[:400], outcome,
                    handler.tools_used, handler.errors,
                )
                append_episode(
                    full[:600], kind="session",
                    outcome=outcome,
                    turns=handler.current_turn,
                    tools_used=handler.tools_used,
                    errors=handler.errors,
                    reflection=reflection,
                    importance=importance,
                )
                # Auto-crystallize successful novel patterns into skills
                if should_crystallize(outcome, handler.current_turn, handler.tools_used, handler.errors):
                    crystallize(raw_query, handler.tools_used, handler.current_turn, full[:400], handler.history_info)
            except Exception as exc:
                output_queue.put({"done": full + f"\n```\n{type(exc).__name__}: {exc}\n```", "source": source})
                append_episode(
                    full[:600], kind="session",
                    outcome="failure",
                    turns=handler.current_turn,
                    tools_used=handler.tools_used,
                    errors=handler.errors + [f"{type(exc).__name__}: {exc}"],
                )
            finally:
                self.gate.end_task()
                self.is_running = False
                self.stop_sig = False
                self.task_queue.task_done()

    def spawn_subagent(self, name: str, input_text: str, llm_no: int = 0, verbose: bool = False) -> Path:
        task_dir = ROOT / "temp" / name
        task_dir.mkdir(parents=True, exist_ok=True)
        for path in task_dir.glob("output*.txt"):
            path.unlink()
        (task_dir / "input.txt").write_text(input_text, encoding="utf-8")
        command = [sys.executable, "-m", "core.runtime", "--task", name, "--llm_no", str(llm_no)]
        if verbose:
            command.append("--verbose")
        subprocess.Popen(command, cwd=str(ROOT), stdout=open(task_dir / "stdout.log", "w"), stderr=open(task_dir / "stderr.log", "w"))
        return task_dir


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", metavar="DIR", help="One-shot file-IO subagent task")
    parser.add_argument("--input", help="Initial prompt for --task mode")
    parser.add_argument("--llm_no", type=int, default=0)
    parser.add_argument("--verbose", action="store_true")
    parser.add_argument("--bg", action="store_true", help="Run in background; print PID and exit")
    args = parser.parse_args()

    if args.bg:
        command = [sys.executable, "-m", "core.runtime"] + [arg for arg in sys.argv[1:] if arg != "--bg"]
        task_dir = ROOT / "temp" / (args.task or "bg")
        task_dir.mkdir(parents=True, exist_ok=True)
        process = subprocess.Popen(command, cwd=str(ROOT), stdout=open(task_dir / "stdout.log", "w"), stderr=open(task_dir / "stderr.log", "w"))
        print(process.pid)
        sys.exit(0)

    runtime = Runtime()
    runtime.next_llm(args.llm_no)
    runtime.verbose = args.verbose
    threading.Thread(target=runtime.run_forever, daemon=True).start()

    if args.task:
        task_dir = ROOT / "temp" / args.task
        task_dir.mkdir(parents=True, exist_ok=True)
        runtime.task_dir = task_dir
        input_file = task_dir / "input.txt"
        if args.input:
            input_file.write_text(args.input, encoding="utf-8")
        raw = input_file.read_text(encoding="utf-8")
        output_queue = runtime.put_task(raw, source="task")
        while True:
            item = output_queue.get(timeout=600)
            if "next" in item:
                (task_dir / "output.txt").write_text(item["next"], encoding="utf-8")
            if "done" in item:
                (task_dir / "output.txt").write_text(item["done"], encoding="utf-8")
                break
        return

    while True:
        try:
            raw = input("> ").strip()
        except EOFError:
            break
        if not raw:
            continue
        output_queue = runtime.put_task(raw)
        item = output_queue.get()
        while "done" not in item:
            print(item.get("next", ""), end="")
            item = output_queue.get()
        print(item["done"])


if __name__ == "__main__":
    main()
