"""Side effects go through fei2_agent_core.decide_approval; a held call never executes."""
from __future__ import annotations

import json
import os
import queue
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fei2_agent_core import PolicyOutcome
from fei2_agent_core.testing import APPROVAL_CHECKS

from core.agent_loop import StepOutcome, agent_runner_loop
from core.approval import ApprovalGate, ApprovalPolicy
from core.handler import HarnessHandler
from core.llm_client import FakeResponse
from tools import code_run, file_ops

SCHEMA_TOOLS = [t["function"]["name"] for t in json.loads((ROOT / "steering" / "tools_schema.json").read_text())]

EXPECTED_TIERS = {
    # reads and in-memory bookkeeping
    "file_read": "auto", "search_memory": "auto", "list_projects": "auto", "list_skills": "auto",
    "list_mcp_servers": "auto", "activate_skill": "auto", "update_working_checkpoint": "auto",
    "start_long_term_update": "auto", "ask_user": "auto",
    # writes inside the data dir
    "file_write": "notify_after", "file_patch": "notify_after", "new_project": "notify_after",
    "onboard_project": "notify_after", "log_decision": "notify_after", "log_meeting": "notify_after",
    "update_tasks": "notify_after", "status_report": "notify_after", "raid_review": "notify_after",
    "generate_ppt": "notify_after", "generate_excel": "notify_after", "generate_gantt": "notify_after",
    "generate_risk_matrix": "notify_after", "create_skill": "notify_after", "delete_skill": "notify_after",
    "spawn_subagent": "notify_after",
    # code execution and external actions
    "code_run": "approve_before", "mcp__github__create_issue": "approve_before",
    # unclassified
    "brand_new_tool": "approve_before",
}


def make_policy(data_dir: Path, **kwargs) -> ApprovalPolicy:
    return ApprovalPolicy.from_config(kwargs, data_root=data_dir, projects_dir=data_dir / "projects", skills_dir=data_dir / "skills")


class _Runtime:
    task_dir = None

    def __init__(self, gate):
        self.gate = gate


def drive(gen):
    """Run a dispatch generator to completion: (yielded chunks, outcome)."""
    chunks = []
    try:
        while True:
            chunks.append(next(gen))
    except StopIteration as stop:
        return chunks, stop.value


class ApprovalTestCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.data = Path(tmp.name).resolve() / "Keel"
        (self.data / "projects").mkdir(parents=True)
        self.outside = Path(tmp.name).resolve() / "elsewhere"
        self.outside.mkdir()
        self.code_calls: list[tuple] = []
        self.write_calls: list[tuple] = []

        def fake_run(code, code_type="python", timeout=60, cwd=None, stop_signal=None):
            self.code_calls.append((code, code_type))
            yield "ran\n"
            return {"status": "success", "stdout": "ok", "exit_code": 0}

        def fake_write(path, content, mode="overwrite"):
            self.write_calls.append((path, content, mode))
            return len(content)

        for target, name, fake in ((code_run, "run", fake_run), (file_ops, "file_write", fake_write)):
            patcher = patch.object(target, name, fake)
            patcher.start()
            self.addCleanup(patcher.stop)

    def handler(self, **cfg) -> HarnessHandler:
        gate = ApprovalGate(make_policy(self.data, **cfg))
        return HarnessHandler(_Runtime(gate), history=[], cwd=self.data / "scratch")

    def call(self, handler, tool, args, content=""):
        return drive(handler.dispatch(tool, dict(args), FakeResponse(content=content)))


class PolicyTierTests(ApprovalTestCase):
    def test_every_schema_tool_has_an_explicit_expected_tier(self):
        self.assertEqual(set(SCHEMA_TOOLS) - set(EXPECTED_TIERS), set())

    def test_default_tiers(self):
        policy = make_policy(self.data)
        args = {
            "file_write": {"path": str(self.data / "projects" / "a" / "x.md")},
            "file_patch": {"path": str(self.data / "projects" / "a" / "x.md")},
            "log_decision": {"project": "a"}, "create_skill": {"name": "s"}, "delete_skill": {"name": "s"},
        }
        for tool, tier in EXPECTED_TIERS.items():
            verdict = policy.evaluate(tool, args.get(tool, {"project": "a"}), cwd=self.data, material="m")
            self.assertEqual(verdict.tier, tier, tool)

    def test_outcomes_follow_the_tier(self):
        policy = make_policy(self.data)
        outcome = lambda tool: policy.evaluate(tool, {"project": "a"}, cwd=self.data, material="m").outcome
        self.assertEqual(outcome("file_read"), PolicyOutcome.ALLOW)
        self.assertEqual(outcome("log_decision"), PolicyOutcome.ALLOW_THEN_NOTIFY)
        self.assertEqual(outcome("code_run"), PolicyOutcome.NEEDS_APPROVAL)

    def test_writes_outside_the_data_dir_need_approval(self):
        policy = make_policy(self.data)
        (self.data / "link").symlink_to(self.outside, target_is_directory=True)
        for path in (self.outside / "x.md", self.data / ".." / "elsewhere" / "x.md", self.data / "link" / "x.md"):
            verdict = policy.evaluate("file_write", {"path": str(path)}, cwd=self.data, material="m")
            self.assertEqual(verdict.tier, "approve_before", str(path))

    def test_relative_paths_resolve_against_the_handler_cwd(self):
        policy = make_policy(self.data)
        inside = policy.evaluate("file_write", {"path": "notes.md"}, cwd=self.data / "scratch", material="m")
        escaping = policy.evaluate("file_write", {"path": "../../elsewhere/n.md"}, cwd=self.data / "scratch", material="m")
        self.assertEqual((inside.tier, escaping.tier), ("notify_after", "approve_before"))

    def test_project_slug_cannot_escape_the_data_dir(self):
        verdict = make_policy(self.data).evaluate("log_decision", {"project": "../../elsewhere"}, cwd=self.data, material="m")
        self.assertEqual(verdict.tier, "approve_before")

    def test_config_extends_write_roots_and_overrides_tiers(self):
        policy = make_policy(self.data, write_roots=[str(self.outside)], tiers={"code_run": "notify_after", "log_decision": "bogus"})
        tier = lambda tool, args: policy.evaluate(tool, args, cwd=self.data, material="m")
        self.assertEqual(tier("file_write", {"path": str(self.outside / "x.md")}).tier, "notify_after")
        self.assertEqual(tier("code_run", {}).outcome, PolicyOutcome.ALLOW_THEN_NOTIFY)
        self.assertEqual(tier("log_decision", {"project": "a"}).outcome, PolicyOutcome.NEEDS_APPROVAL)  # unknown tier fails closed

    def test_cost_thresholds_come_from_config(self):
        from fei2_agent_core import decide_approval, RiskTier
        policy = make_policy(self.data, thresholds={"auto_max_cost": "0.5", "notify_max_cost": "bad"})
        self.assertEqual(policy.thresholds.auto_max_cost, 0.5)
        self.assertEqual(policy.thresholds.notify_max_cost, 0.0)
        self.assertTrue(decide_approval(RiskTier.AUTO, estimated_cost=0.4, thresholds=policy.thresholds).allowed)
        self.assertFalse(decide_approval(RiskTier.AUTO, estimated_cost=0.6, thresholds=policy.thresholds).allowed)


class ContractKitTests(ApprovalTestCase):
    def test_policy_decide_honours_the_core_approval_contract(self):
        policy = make_policy(self.data)
        for name, check in APPROVAL_CHECKS.items():
            with self.subTest(name):
                check(policy.decide)


class HeldCallsNeverExecuteTests(ApprovalTestCase):
    def test_code_run_is_held_and_does_not_run(self):
        handler = self.handler()
        for code_type in ("python", "bash", "powershell"):
            chunks, outcome = self.call(handler, "code_run", {"type": code_type, "code": "print(1)"})
            self.assertTrue(outcome.should_exit)
            self.assertEqual(outcome.data["status"], "INTERRUPT")
            self.assertEqual(outcome.data["data"]["candidates"], ["/approve", "/deny"])
            self.assertIn("Approval needed", outcome.data["data"]["question"])
        self.assertEqual(self.code_calls, [])
        self.assertEqual(len(handler.gate.pending), 3)

    def test_file_write_outside_the_data_dir_is_held_and_does_not_write(self):
        target = self.outside / "x.md"
        _, outcome = self.call(self.handler(), "file_write", {"path": str(target)}, content="<file_content>hi</file_content>")
        self.assertTrue(outcome.should_exit)
        self.assertEqual(self.write_calls, [])

    def test_file_patch_outside_the_data_dir_is_held(self):
        target = self.outside / "x.md"
        target.write_text("old", encoding="utf-8")
        _, outcome = self.call(self.handler(), "file_patch", {"path": str(target), "old_content": "old", "new_content": "new"})
        self.assertTrue(outcome.should_exit)
        self.assertEqual(target.read_text(encoding="utf-8"), "old")

    def test_external_mcp_call_is_held(self):
        class Manager:
            calls: list = []

            def call_tool(self, name, args):
                self.calls.append(name)
                return "done"

        handler = self.handler()
        handler.runtime.mcp_manager = Manager()
        _, outcome = self.call(handler, "mcp__github__create_issue", {"title": "x"})
        self.assertTrue(outcome.should_exit)
        self.assertEqual(Manager.calls, [])

    def test_unclassified_tool_fails_closed(self):
        ran: list = []

        class Handler(HarnessHandler):
            def do_mystery(self, args, response):
                ran.append(args)
                return StepOutcome("done", next_prompt="\n")
                yield  # pragma: no cover

        handler = Handler(_Runtime(ApprovalGate(make_policy(self.data))), cwd=self.data / "scratch")
        _, outcome = self.call(handler, "mystery", {})
        self.assertTrue(outcome.should_exit)
        self.assertEqual(ran, [])

    def test_unknown_tool_name_still_just_errors(self):
        _, outcome = self.call(self.handler(), "no_such_tool", {})
        self.assertTrue(outcome.next_prompt.startswith("Unknown tool"))

    def test_agent_loop_stops_at_a_held_call(self):
        class Call:
            id = "t1"
            function = type("F", (), {"name": "code_run", "arguments": json.dumps({"type": "python", "code": "print(1)"})})()

        class Client:
            backend = type("B", (), {"history": [], "model": "s", "extra_sys_prompt": ""})()
            last_tools = ""

            def chat(self, messages, tools=None):
                yield ""
                return FakeResponse("", tool_calls=[Call()])

        handler = self.handler()
        gen = agent_runner_loop(Client(), "sys", "go", handler, [], max_turns=3, verbose=False)
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            result = stop.value
        self.assertEqual(result["result"], "EXITED")
        self.assertEqual(result["data"]["intent"], "HUMAN_INTERVENTION")
        self.assertEqual(self.code_calls, [])
        self.assertIn("Approval needed", handler.status_footer())


class NotifyAfterTests(ApprovalTestCase):
    def test_write_inside_the_data_dir_runs_then_is_reported(self):
        handler = self.handler()
        target = self.data / "projects" / "a" / "n.md"
        chunks, outcome = self.call(handler, "file_write", {"path": str(target)}, content="<file_content>hi</file_content>")
        self.assertEqual(self.write_calls, [(str(target), "hi", "overwrite")])
        self.assertFalse(outcome.should_exit)
        self.assertTrue(any(c.startswith("[Notice] file_write") for c in chunks))
        self.assertIn(str(target), handler.status_footer())

    def test_failed_write_is_not_reported_as_taken(self):
        handler = self.handler()
        self.call(handler, "file_write", {"path": str(self.data / "n.md")}, content="no block here")
        self.assertEqual(handler.notices, [])

    def test_reads_run_silently(self):
        handler = self.handler()
        target = self.outside / "r.txt"
        target.write_text("hello", encoding="utf-8")
        chunks, outcome = self.call(handler, "file_read", {"path": str(target)})
        self.assertIn("hello", outcome.data)
        self.assertEqual((handler.notices, handler.status_footer()), ([], ""))


class ApproveFlowTests(ApprovalTestCase):
    def test_approval_covers_exactly_the_held_action_once(self):
        handler = self.handler()
        gate = handler.gate
        args = {"type": "python", "code": "print(1)"}
        self.call(handler, "code_run", args)
        held = gate.approve_pending()
        self.assertEqual(len(held), 1)
        self.assertIn("print(1)", held[0].retry)

        _, changed = self.call(handler, "code_run", {"type": "python", "code": "print(2)"})
        self.assertTrue(changed.should_exit)  # materially different request: not covered
        self.assertEqual(self.code_calls, [])

        _, outcome = self.call(handler, "code_run", args)
        self.assertEqual(outcome.data["status"], "success")
        self.assertEqual(self.code_calls, [("print(1)", "python")])

        _, again = self.call(handler, "code_run", args)
        self.assertTrue(again.should_exit)  # single use
        self.assertEqual(len(self.code_calls), 1)

    def test_approval_does_not_outlive_the_task(self):
        handler = self.handler()
        self.call(handler, "code_run", {"type": "python", "code": "x"})
        handler.gate.approve_pending()
        handler.gate.end_task()
        _, outcome = self.call(handler, "code_run", {"type": "python", "code": "x"})
        self.assertTrue(outcome.should_exit)
        self.assertEqual(self.code_calls, [])

    def test_slash_commands(self):
        from core.runtime import Runtime

        runtime = Runtime()
        runtime.gate = ApprovalGate(make_policy(self.data))
        out: queue.Queue = queue.Queue()
        self.assertIsNone(runtime._handle_slash("/approve", out))
        self.assertIn("Nothing is waiting", out.get_nowait()["done"])

        handler = HarnessHandler(runtime, history=[], cwd=self.data / "scratch")
        self.call(handler, "code_run", {"type": "bash", "code": "echo hi", "cwd": str(self.data)})
        follow_up = runtime._handle_slash("/approve", out)
        self.assertIn("echo hi", follow_up)
        self.assertIn(f"cwd={self.data}", follow_up)
        self.assertEqual(self.code_calls, [])

        self.call(handler, "code_run", {"type": "bash", "code": "echo hi", "cwd": str(self.data)})
        self.assertEqual(self.code_calls, [("echo hi", "bash")])

        self.call(handler, "code_run", {"type": "bash", "code": "rm x"})
        self.assertIsNone(runtime._handle_slash("/deny", out))
        self.assertIn("Dropped 1", out.get_nowait()["done"])
        self.assertEqual(runtime.gate.pending, {})


if __name__ == "__main__":
    unittest.main()
