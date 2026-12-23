"""Concrete handler for the harness runtime."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Any

from fei2_agent_core import EvidenceOutcome, PolicyOutcome

from .agent_loop import BaseHandler, StepOutcome
from .approval import ApprovalDetails, Held, build_gate
from .memory import PROJECTS, ROOT, get_global_memory, append_episode, log_access, search_memory
from .skills import list_skills, load_skill, create_skill, delete_skill, active_skills_prompt
from tools import artifacts, ask_user, code_run, file_ops, pm_tools, project_tools, working_memory_tools
from tools.onboard import onboard_project

AUTO_COMPACT_THRESHOLD = int(os.environ.get("KEEL_AUTO_COMPACT_THRESHOLD", "80"))
_RESERVED_WORKING_INTERNAL = ("_compact_advised",)


class HarnessHandler(BaseHandler):
    def __init__(self, runtime, history: list | None = None, cwd: str | os.PathLike | None = None):
        super().__init__()
        self.runtime = runtime
        self.cwd = Path(cwd or (ROOT / "temp")).resolve()
        self.cwd.mkdir(parents=True, exist_ok=True)
        self.working: dict[str, Any] = {}
        self.history_info: list[str] = list(history or [])
        self.code_stop_signal: list[int] = []
        self.active_skills: list[str] = []
        self.artifacts: list[str] = []
        self.tools_used: list[str] = []
        self.errors: list[str] = []
        self.gate = getattr(runtime, "gate", None) or build_gate()
        self.notices: list[str] = []

    def tool_after_callback(self, tool_name, args, response, ret):
        # Track artifact paths so we can attach them to the episode log when
        # the task ends. Skip read-only tools that just return a path field.
        if tool_name in ("file_read", "search_memory", "list_projects", "list_skills", "list_mcp_servers"):
            return None
        data = getattr(ret, "data", None) if ret is not None else None
        if isinstance(data, dict):
            for key in ("path", "output_path", "file"):
                value = data.get(key)
                if isinstance(value, str) and value:
                    self.artifacts.append(value)
                    break
        return None

    def _abs(self, path: str) -> str:
        if not path:
            return ""
        target = Path(path)
        return str(target if target.is_absolute() else (self.cwd / target).resolve())

    def _extract_block(self, response, code_type: str):
        code_map = {"python": "python|py", "powershell": "powershell|ps1|pwsh", "bash": "bash|sh|shell"}
        pattern = code_map.get(code_type, re.escape(code_type))
        matches = re.findall(rf"```(?:{pattern})\n(.*?)\n```", getattr(response, "content", "") or "", re.DOTALL)
        return matches[-1].strip() if matches else None

    def do_file_read(self, args, response):
        path = self._abs(args.get("path", ""))
        yield f"\n[Action] Reading file: {path}\n"
        result = file_ops.file_read(path, start=args.get("start", 1), keyword=args.get("keyword"), count=args.get("count", 200), show_linenos=args.get("show_linenos", True))
        log_access(path)
        return StepOutcome(result, next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_file_write(self, args, response):
        path = self._abs(args.get("path", ""))
        mode = args.get("mode", "overwrite")
        yield f"[Action] {mode} file: {os.path.basename(path)}\n"
        content = file_ops.extract_content_block(getattr(response, "content", "") or "")
        if not content:
            return StepOutcome({"status": "error", "msg": "No content found."}, next_prompt="\n")
        content = file_ops.expand_file_refs(content, base_dir=str(self.cwd))
        written = file_ops.file_write(path, content, mode=mode)
        yield f"[Status] OK ({written} bytes)\n"
        return StepOutcome({"status": "success", "bytes": written}, next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_file_patch(self, args, response):
        path = self._abs(args.get("path", ""))
        yield f"[Action] Patching: {path}\n"
        new_content = file_ops.expand_file_refs(args.get("new_content", ""), base_dir=str(self.cwd))
        result = file_ops.file_patch(path, args.get("old_content", ""), new_content)
        yield f"{result}\n"
        return StepOutcome(result, next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_code_run(self, args, response):
        code_type = args.get("type", "python")
        code = args.get("code") or args.get("script") or self._extract_block(response, code_type)
        if not code:
            return StepOutcome({"status": "error", "msg": "No code found."}, next_prompt="\n")
        result = yield from code_run.run(code, code_type, args.get("timeout", 60), cwd=self._abs(args.get("cwd") or "./"), stop_signal=self.code_stop_signal)
        return StepOutcome(result, next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_ask_user(self, args, response):
        yield "Waiting for user...\n"
        result = ask_user.ask_user(args.get("question", ""), args.get("candidates") or [])
        return StepOutcome(result, next_prompt="", should_exit=True)

    def do_update_working_checkpoint(self, args, response):
        return working_memory_tools.update_checkpoint(self, args)

    def do_start_long_term_update(self, args, response):
        return working_memory_tools.start_long_term_update(self, args)

    def do_search_memory(self, args, response):
        hits = search_memory(args.get("query", ""), max_hits=args.get("max_hits", 20))
        return StepOutcome(hits, next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_new_project(self, args, response):
        return project_tools.new_project(args, anchor=self._anchor(skip=False))

    def do_list_projects(self, args, response):
        return project_tools.list_projects_tool(args, anchor=self._anchor(skip=False))

    def do_onboard_project(self, args, response):
        return onboard_project(args, anchor=self._anchor(skip=False))


    def do_log_decision(self, args, response):
        return pm_tools.log_decision(args, anchor=self._anchor(skip=False))

    def do_log_meeting(self, args, response):
        return pm_tools.log_meeting(args, anchor=self._anchor(skip=False))

    def do_update_tasks(self, args, response):
        return pm_tools.update_tasks(args, anchor=self._anchor(skip=False))

    def do_status_report(self, args, response):
        return pm_tools.status_report(args, anchor=self._anchor(skip=False))

    def do_raid_review(self, args, response):
        return pm_tools.raid_review(args, anchor=self._anchor(skip=False))

    def do_generate_ppt(self, args, response):
        return artifacts.generate_ppt(args, anchor=self._anchor(skip=False))

    def do_generate_excel(self, args, response):
        return artifacts.generate_excel(args, anchor=self._anchor(skip=False))

    def do_generate_gantt(self, args, response):
        return artifacts.generate_gantt(args, anchor=self._anchor(skip=False))

    def do_generate_risk_matrix(self, args, response):
        return artifacts.generate_risk_matrix(args, anchor=self._anchor(skip=False))

    def do_list_skills(self, args, response):
        return StepOutcome(list_skills(), next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_activate_skill(self, args, response):
        name = args.get("name", "")
        skill = load_skill(name)
        if not skill:
            return StepOutcome({"error": f"Skill '{name}' not found"}, next_prompt="\n")
        if name not in self.active_skills:
            self.active_skills.append(name)
        prompt = active_skills_prompt(self.active_skills)
        return StepOutcome(
            {"status": "activated", "name": name},
            next_prompt=prompt + "\n" + self._anchor(skip=False),
        )

    def do_create_skill(self, args, response):
        name = args.get("name", "")
        content = args.get("content", "")
        if not name or not content:
            return StepOutcome({"error": "name and content required"}, next_prompt="\n")
        tools = args.get("tools") or None
        path = create_skill(name, content, tools)
        yield f"[Action] Created skill: {name}\n"
        return StepOutcome({"status": "created", "path": str(path)}, next_prompt=self._anchor(skip=False))

    def do_delete_skill(self, args, response):
        name = args.get("name", "")
        ok = delete_skill(name)
        if name in self.active_skills:
            self.active_skills.remove(name)
        return StepOutcome(
            {"status": "deleted" if ok else "not_found", "name": name},
            next_prompt=self._anchor(skip=False),
        )

    def do_list_mcp_servers(self, args, response):
        mcp = getattr(self.runtime, "mcp_manager", None)
        servers = mcp.list_servers() if mcp else []
        return StepOutcome(servers, next_prompt=self._anchor(skip=args.get("_index", 0) > 0))

    def do_spawn_subagent(self, args, response):
        runtime = self.runtime
        if runtime is None or not hasattr(runtime, "spawn_subagent"):
            return StepOutcome({"error": "Runtime does not expose spawn_subagent"}, next_prompt="\n")
        task_text = args.get("task") or ""
        if not task_text.strip():
            return StepOutcome({"error": "task is required"}, next_prompt="\n")
        wait = bool(args.get("wait", True))
        timeout = int(args.get("timeout", 300))
        name = args.get("name") or f"sub_{int(time.time() * 1000) % 10**9}"
        yield f"[Action] Spawning subagent: {name}\n"
        task_dir = runtime.spawn_subagent(name, task_text, llm_no=int(args.get("llm_no", 0)), verbose=False)
        if not wait:
            return StepOutcome(
                {"status": "spawned", "task_dir": str(task_dir), "name": name},
                next_prompt=self._anchor(skip=args.get("_index", 0) > 0),
            )
        output_path = Path(task_dir) / "output.txt"
        deadline = time.time() + timeout
        while time.time() < deadline:
            if output_path.exists():
                text = output_path.read_text(encoding="utf-8", errors="replace")
                if text.strip():
                    return StepOutcome(
                        {"status": "done", "name": name, "output": text[-8000:]},
                        next_prompt=self._anchor(skip=args.get("_index", 0) > 0),
                    )
            time.sleep(1.0)
        partial = output_path.read_text(encoding="utf-8", errors="replace") if output_path.exists() else ""
        return StepOutcome(
            {"status": "timeout", "name": name, "partial": partial[-4000:]},
            next_prompt=self._anchor(skip=args.get("_index", 0) > 0),
        )

    def _expand(self, text: str) -> str:
        """What the write tools will actually write: `{{file:...}}` references resolved."""
        try:
            return file_ops.expand_file_refs(text, base_dir=str(self.cwd))
        except ValueError:
            return text  # a bad reference fails the tool itself; nothing is written

    def _approval_details(self, tool_name, args, response) -> ApprovalDetails:
        if tool_name == "code_run":
            code_type = args.get("type", "python")
            code = args.get("code") or args.get("script") or self._extract_block(response, code_type) or ""
            return ApprovalDetails.build(tool_name, args, code=code, code_type=code_type, cwd=self._abs(args.get("cwd") or "./"))
        if tool_name == "file_write":
            content = file_ops.extract_content_block(getattr(response, "content", "") or "") or ""
            return ApprovalDetails.build(
                tool_name, args, path=self._abs(args.get("path", "")), mode=args.get("mode", "overwrite"), content=self._expand(content),
            )
        if tool_name == "file_patch":
            patch_args = {**args, "path": self._abs(args.get("path", "")), "new_content": self._expand(str(args.get("new_content", "")))}
            return ApprovalDetails.build(tool_name, patch_args, path=patch_args["path"])
        return ApprovalDetails.build(tool_name, args)

    def _held(self, held: Held, reason: str) -> StepOutcome:
        question = (
            f"Approval needed [{held.id}] before running {held.summary}. Reason: {reason}. "
            f"Run /pending to read the full payload (sha256 {held.fingerprint[:16]}), then /approve {held.id} to allow it once, or /deny."
        )
        return StepOutcome(ask_user.ask_user(question, [f"/approve {held.id}", "/deny"]), next_prompt="", should_exit=True)

    @staticmethod
    def _classify(outcome) -> tuple[EvidenceOutcome, str]:
        data = getattr(outcome, "data", None)
        if isinstance(data, dict):
            if data.get("status") == "INTERRUPT":
                return EvidenceOutcome.INCONCLUSIVE, "waiting for the user"
            if data.get("status") == "error" or "error" in data:
                return EvidenceOutcome.FAIL, str(data.get("msg") or data.get("error") or "error")
        if isinstance(data, str) and data.startswith("Error:"):
            return EvidenceOutcome.FAIL, data
        return EvidenceOutcome.PASS, ""

    def _project_of(self, args) -> str | None:
        slug = args.get("project") or args.get("slug")
        if isinstance(slug, str) and slug:
            return slug
        path = args.get("path")
        if isinstance(path, str) and path:
            try:
                return Path(self._abs(path)).relative_to(PROJECTS.resolve()).parts[0]
            except (ValueError, IndexError):
                return None
        return None

    def _record_evidence(self, tool_name, args, outcome: EvidenceOutcome, detail: str = "") -> None:
        recorder = getattr(self.runtime, "evidence", None)
        if recorder is None:
            return
        actor = f"keel-agent:{getattr(self.runtime, 'role_id', 'orchestrator')}"
        try:
            recorder.tool_outcome(tool_name, self._project_of(args), outcome, actor, detail)
        except (OSError, ValueError):
            pass  # evidence must never break a tool call

    def status_footer(self) -> str:
        """What the user must see after a task: held actions and notify-after side effects."""
        parts = []
        if self.gate.pending:
            lines = [f"- [{held.id}] {held.summary}" for held in self.gate.pending.values()]
            parts.append(
                "Approval needed (nothing was run):\n" + "\n".join(lines)
                + "\nRun /pending to read exactly what would run, then /approve <id> to allow one once, or /deny."
            )
        if self.notices:
            parts.append("Actions taken without asking first:\n" + "\n".join(f"- {n}" for n in self.notices))
        return ("\n\n" + "\n\n".join(parts)) if parts else ""

    def dispatch(self, tool_name, args, response, index=0):
        if tool_name not in ("no_tool", "bad_json") and tool_name not in self.tools_used:
            self.tools_used.append(tool_name)
        verdict = None
        if tool_name.startswith("mcp__") or hasattr(self, f"do_{tool_name}"):
            details = self._approval_details(tool_name, args, response)
            summary = details.summary
            verdict = self.gate.policy.evaluate(tool_name, args, cwd=self.cwd, material=details.material)
            if not self.gate.admit(verdict, details):
                held = self.gate.held_for(verdict)
                yield f"[Approval] {summary} held: {verdict.decision.reason}\n"
                self._record_evidence(tool_name, args, EvidenceOutcome.INCONCLUSIVE, "held: approval needed")
                return self._held(held, verdict.decision.reason)
        try:
            outcome = yield from self._run_tool(tool_name, args, response, index)
        except Exception as exc:
            if verdict is not None:
                self._record_evidence(tool_name, args, EvidenceOutcome.FAIL, f"{type(exc).__name__}: {exc}")
            raise
        if verdict is not None and tool_name != "no_tool":
            self._record_evidence(tool_name, args, *self._classify(outcome))
        if verdict is not None and verdict.outcome is PolicyOutcome.ALLOW_THEN_NOTIFY:
            data = getattr(outcome, "data", None)
            failed = isinstance(data, dict) and (data.get("status") == "error" or "error" in data)
            if not failed:
                self.notices.append(details.label)
                yield f"[Notice] {details.label}\n"
        return outcome

    def _run_tool(self, tool_name, args, response, index=0):
        # Check if it's an MCP tool call
        if tool_name.startswith("mcp__"):
            mcp = getattr(self.runtime, "mcp_manager", None)
            if not mcp:
                return StepOutcome({"error": "No MCP manager"}, next_prompt="\n")
            yield f"🛠️ MCP: {tool_name}\n"
            result = mcp.call_tool(tool_name, args)
            return StepOutcome(result, next_prompt=self._anchor(skip=index > 0))
        # Default dispatch
        return (yield from super().dispatch(tool_name, args, response, index))

    def do_no_tool(self, args, response):
        content = (getattr(response, "content", "") or "").strip()
        if not content:
            self.errors.append("empty_response")
            yield "[Warn] Empty response. Asking model to retry with tool use.\n"
            return StepOutcome({}, next_prompt="[System] Blank response — regenerate and call a tool.")
        yield "[Info] Final response.\n"
        return StepOutcome({"message": content}, next_prompt=None)

    def _anchor(self, skip: bool = False) -> str:
        if skip:
            return "\n"
        recent = "\n".join(self.history_info[-40:])
        out = [f"\n### [WORKING MEMORY]\n<history>\n{recent}\n</history>", f"Current turn: {self.current_turn}"]
        slots = []
        for key, value in self.working.items():
            if key in _RESERVED_WORKING_INTERNAL or value in (None, ""):
                continue
            slots.append(f"<{key}>{value}</{key}>")
        if slots:
            out.append("\n".join(slots))
        if self.working.get("related_sop"):
            out.append(f"If unclear, re-read {self.working['related_sop']}.")
        return "\n".join(out)

    def turn_end_callback(self, response, tool_calls, tool_results, turn, next_prompt, exit_reason):
        content = getattr(response, "content", "") or ""
        clean = re.sub(r"```.*?```|<thinking>.*?</thinking>", "", content, flags=re.DOTALL)
        match = re.search(r"<summary>(.*?)</summary>", clean, re.DOTALL)
        if match:
            summary = match.group(1).strip()
        else:
            tool_call = tool_calls[0]
            summary = f"called {tool_call['tool_name']}"
            if tool_call["tool_name"] == "no_tool":
                summary = "(direct reply, no tool)"
            else:
                next_prompt += "\n[Reminder] Missing <summary>."
        self.history_info.append(f"[Agent T{turn}] {summary[:120]}")
        if turn % 7 == 0:
            next_prompt += "\n\n[Nudge] If no progress, switch strategy or ask the user."
        elif turn % 10 == 0:
            next_prompt += "\n" + get_global_memory()
        if (
            len(self.history_info) >= AUTO_COMPACT_THRESHOLD
            and not self.working.get("_compact_advised")
        ):
            next_prompt += (
                f"\n\n[System] Working history has grown to {len(self.history_info)} entries — "
                "if the user is still in the loop, suggest `/compact <hint>` to keep the anchor lean."
            )
            self.working["_compact_advised"] = True
        if exit_reason:
            tools_used = sorted({tc.get("tool_name", "") for tc in tool_calls if tc.get("tool_name") not in ("", "no_tool")})
            tags = list(tools_used)
            for path in self.artifacts:
                tag = f"artifact:{os.path.basename(path)}"
                if tag not in tags:
                    tags.append(tag)
            append_episode(summary, kind="session", tags=tags)
        return next_prompt
