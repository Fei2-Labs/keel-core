"""Cost events for every model call and evidence events for tool outcomes (file-backed JSONL)."""
from __future__ import annotations

import queue
import sys
import tempfile
import threading
import unittest
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fei2_agent_core import CostEvent, EvidenceOutcome
from fei2_agent_core.llm import AnthropicProvider, estimate_cost
from fei2_agent_core.testing import COST_SINK_CHECKS

from core.approval import ApprovalGate, ApprovalPolicy
from core.handler import HarnessHandler
from core.llm_client import AnthropicBackend, EchoBackend, FakeResponse, KiroAcpBackend, LLMClient
from core.telemetry import CostRecorder, EvidenceRecorder, JsonlCostSink, JsonlEvidenceLog
from tools import code_run

from test_llm_providers import FAKE_KIRO, FakeAnthropic, SYSTEM_AND_USER, TOOLS, anthropic_reply


class TempDirCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()


class JsonlCostSinkContractTests(TempDirCase):
    def test_core_cost_sink_contract_kit(self):
        counter = iter(range(1000))
        for name, check in COST_SINK_CHECKS.items():
            with self.subTest(name):
                check(lambda: JsonlCostSink(self.dir / f"cost-{next(counter)}.jsonl"))

    def test_events_survive_a_new_sink_and_stay_idempotent(self):
        path = self.dir / "events" / "cost.jsonl"
        recorder = CostRecorder(JsonlCostSink(path), "s1")
        recorder(FakeResponse("x", provider="anthropic", model="claude-sonnet-4-20250514", input_tokens=1000, output_tokens=100))
        reopened = JsonlCostSink(path)
        (event,) = reopened.events()
        self.assertEqual((event.provider, event.units, event.work_item_id), ("anthropic", Decimal(1100), "keel-session:s1"))
        self.assertFalse(reopened.record(event))  # the first sink already wrote this key
        self.assertEqual(len(path.read_text().splitlines()), 1)

    def test_torn_trailing_line_is_ignored_until_complete(self):
        path = self.dir / "cost.jsonl"
        sink = JsonlCostSink(path)
        recorder = CostRecorder(sink, "s1")
        recorder(FakeResponse("x", provider="anthropic", model="m", input_tokens=1, output_tokens=1))
        with path.open("ab") as handle:
            handle.write(b'{"idempotency_key": "torn"')
        self.assertEqual(len(JsonlCostSink(path).events()), 1)

    def test_two_sinks_on_one_file_agree_on_duplicates(self):
        path = self.dir / "cost.jsonl"
        a, b = JsonlCostSink(path), JsonlCostSink(path)
        event = CostEvent(
            id="c1", provider="p", unit="tokens", units=Decimal(1), amount=Decimal("0.1"), currency="USD",
            occurred_at=datetime.now(timezone.utc), idempotency_key="k", work_item_id="w",
        )
        self.assertTrue(a.record(event))
        self.assertFalse(b.record(event))


class CostPerModelCallTests(TempDirCase):
    def client(self, backend, recorder):
        client = LLMClient(backend)
        client.on_call = recorder
        return client

    def test_every_call_is_priced_with_the_core_table(self):
        sink = JsonlCostSink(self.dir / "cost.jsonl")
        recorder = CostRecorder(sink, "s1")
        backend = AnthropicBackend("k")
        backend.provider = AnthropicProvider(client=FakeAnthropic([anthropic_reply("hi"), anthropic_reply("", "tu_1")]))
        client = self.client(backend, recorder)
        list(client.chat(SYSTEM_AND_USER))
        list(client.chat(SYSTEM_AND_USER, tools=TOOLS))

        first, second = sink.events()
        self.assertEqual((first.units, second.units), (Decimal(5), Decimal(5)))
        self.assertEqual(first.amount, Decimal(str(estimate_cost(backend.model, 3, 2))).quantize(Decimal("0.00000001")))
        self.assertEqual({e.idempotency_key for e in (first, second)}, {"s1:1", "s1:2"})
        self.assertEqual((recorder.calls, recorder.tokens, recorder.total), (2, 10, first.amount + second.amount))

    def test_echo_is_free_and_kiro_without_usage_is_marked_unknown(self):
        sink = JsonlCostSink(self.dir / "cost.jsonl")
        recorder = CostRecorder(sink, "s1")
        list(self.client(EchoBackend(), recorder).chat([{"role": "user", "content": "hello there"}]))
        kiro = self.dir / "kiro-cli"
        kiro.write_text(FAKE_KIRO)
        kiro.chmod(0o755)
        backend = KiroAcpBackend(str(kiro))
        self.addCleanup(lambda: backend.provider._proc and backend.provider._proc.kill())
        list(self.client(backend, recorder).chat([{"role": "user", "content": "ping"}]))

        echo, kiro_event = sink.events()
        self.assertEqual(echo.provider, "echo")
        self.assertGreater(echo.units, 0)  # tokens are counted, nothing is charged
        self.assertEqual(echo.amount, Decimal(0))
        self.assertEqual((echo.unit, kiro_event.unit), ("tokens", "usage-unreported"))  # unknown is not "free"
        self.assertEqual((kiro_event.provider, kiro_event.units, kiro_event.amount), ("kiro-acp", Decimal(0), Decimal(0)))
        self.assertEqual(recorder.unknown_calls, 1)
        reread = JsonlCostSink(sink.path).events()
        self.assertEqual([e.unit for e in reread], ["tokens", "usage-unreported"])

    def test_a_transport_error_reported_as_text_is_not_a_model_call(self):
        sink = JsonlCostSink(self.dir / "cost.jsonl")
        client = self.client(KiroAcpBackend("/nonexistent/kiro-cli"), CostRecorder(sink, "s1"))
        list(client.chat([{"role": "user", "content": "x"}]))
        self.assertEqual(sink.events(), ())

    def test_accounting_failure_never_breaks_the_model_call(self):
        client = LLMClient(EchoBackend())
        client.on_call = lambda response: 1 / 0
        self.assertIn("Echo", "".join(client.chat([{"role": "user", "content": "hi"}])))


class StatusCommandTests(TempDirCase):
    def test_status_shows_session_cost(self):
        from core.runtime import Runtime

        runtime = Runtime()
        runtime.cost = CostRecorder(JsonlCostSink(self.dir / "cost.jsonl"), runtime.session_id)
        runtime.cost(FakeResponse("x", provider="anthropic", model="claude-sonnet-4-20250514", input_tokens=1_000_000, output_tokens=0))
        out: queue.Queue = queue.Queue()
        self.assertIsNone(runtime._handle_slash("/status", out))
        text = out.get_nowait()["done"]
        self.assertIn(runtime.session_id, text)
        self.assertIn("Model calls: 1   Tokens: 1,000,000   Cost: $3.0000", text)


    def test_status_says_unknown_when_a_call_reported_no_usage(self):
        from core.runtime import Runtime

        runtime = Runtime()
        runtime.cost = CostRecorder(JsonlCostSink(self.dir / "cost.jsonl"), runtime.session_id)
        runtime.cost(FakeResponse("x", provider="kiro-acp", model="kiro"))
        runtime.cost(FakeResponse("x", provider="anthropic", model="claude-sonnet-4-20250514", input_tokens=1_000_000))
        out: queue.Queue = queue.Queue()
        runtime._handle_slash("/status", out)
        text = out.get_nowait()["done"]
        self.assertIn("Cost: $3.0000  (+ 1 call(s) of unknown cost)", text)
        self.assertIn("Unknown: 1 call(s)", text)
        self.assertNotIn("$0.0000", text)


class EvidenceTests(TempDirCase):
    def setUp(self):
        super().setUp()
        self.log = JsonlEvidenceLog(self.dir / "events" / "evidence.jsonl")
        data = self.dir / "Keel"
        (data / "projects" / "alpha").mkdir(parents=True)
        self.data = data
        policy = ApprovalPolicy.from_config({}, data_root=data, projects_dir=data / "projects", skills_dir=data / "skills")

        class Runtime:
            task_dir = None
            role_id = "reviewer"

        self.runtime = Runtime()
        self.runtime.gate = ApprovalGate(policy)
        self.runtime.evidence = EvidenceRecorder(self.log, "s1")
        self.handler = HarnessHandler(self.runtime, history=[], cwd=data / "scratch")
        for patcher in (patch.object(code_run, "run", lambda *a, **k: (yield "x")), patch("core.handler.log_access")):
            patcher.start()
            self.addCleanup(patcher.stop)

    def run_tool(self, tool, args, content=""):
        gen = self.handler.dispatch(tool, dict(args), FakeResponse(content))
        try:
            while True:
                next(gen)
        except StopIteration as stop:
            return stop.value

    def test_success_failure_and_held_are_logged_with_tool_project_and_actor(self):
        with patch("core.handler.PROJECTS", self.data / "projects"):
            self.run_tool("file_write", {"path": str(self.data / "projects" / "alpha" / "n.md")}, "<file_content>hi</file_content>")
            self.run_tool("file_read", {"path": str(self.data / "projects" / "alpha" / "missing.md")})
            self.run_tool("code_run", {"type": "python", "code": "print(1)"})
        events = self.log.events()
        self.assertEqual([e.kind for e in events], ["tool.file_write", "tool.file_read", "tool.code_run"])
        self.assertEqual([e.outcome for e in events], [EvidenceOutcome.PASS, EvidenceOutcome.FAIL, EvidenceOutcome.INCONCLUSIVE])
        self.assertEqual([e.subject_id for e in events], ["project:alpha", "project:alpha", "keel:unscoped"])
        self.assertTrue(all(e.actor_id == "keel-agent:reviewer" for e in events))
        self.assertIn("not found", events[1].detail)
        self.assertEqual(events[2].detail, "held: approval needed")

    def test_a_raising_tool_is_logged_as_failure_and_still_raises(self):
        class Handler(HarnessHandler):
            def do_file_read(self, args, response):
                raise RuntimeError("boom")
                yield  # pragma: no cover

        handler = Handler(self.runtime, cwd=self.data / "scratch")
        with self.assertRaises(RuntimeError):
            list(handler.dispatch("file_read", {"path": "x"}, FakeResponse("")))
        (event,) = self.log.events()
        self.assertEqual((event.outcome, event.detail), (EvidenceOutcome.FAIL, "RuntimeError: boom"))

    def test_direct_replies_are_not_tool_outcomes(self):
        self.run_tool("no_tool", {})
        self.assertEqual(self.log.events(), ())

    def test_a_broken_evidence_log_never_breaks_a_tool_call(self):
        self.runtime.evidence = EvidenceRecorder(JsonlEvidenceLog(self.dir / "file-not-dir" / "e.jsonl"), "s1")
        (self.dir / "file-not-dir").write_text("blocker")
        outcome = self.run_tool("update_working_checkpoint", {"key_info": "k"})
        self.assertEqual(outcome.data["result"], "updated")

    def test_concurrent_recording_keeps_every_event_once(self):
        recorder = EvidenceRecorder(self.log, "s2")
        threads = [threading.Thread(target=recorder.tool_outcome, args=("file_read", None, EvidenceOutcome.PASS, "a")) for _ in range(20)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(len(self.log.events()), 20)
        self.assertEqual(len((self.dir / "events" / "evidence.jsonl").read_text().splitlines()), 20)


if __name__ == "__main__":
    unittest.main()
