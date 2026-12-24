"""Keel's model layer on fei2-agent-core: provider conformance, tool-turn replay, auto-detect order."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fei2_agent_core.llm import AnthropicProvider, EchoProvider, KiroAcpProvider, LLMProvider, OpenAICompatibleProvider, ProviderRequest
from core.llm_client import DEFAULT_CONTEXT_BUDGET_TOKENS, estimate_tokens, AnthropicBackend, EchoBackend, KiroAcpBackend, OpenAIBackend, load_clients_from_env

TOOLS = [{"type": "function", "function": {"name": "file_read", "description": "Read.", "parameters": {
    "type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
SYSTEM_AND_USER = [{"role": "system", "content": "be brief"}, {"role": "user", "content": "read a.txt"}]

# A stand-in `kiro-cli acp`: JSON-RPC lines in, `agent_message_chunk` notifications + result out.
FAKE_KIRO = """#!/usr/bin/env python3
import json, sys, time
for line in sys.stdin:
    msg = json.loads(line)
    method = msg["method"]
    if method == "session/prompt":
        text = msg["params"]["prompt"][0]["text"]
        reply = '<tool_call>{"name": "file_read", "arguments": {"path": "a.txt"}}</tool_call>' if "Available Tools" in text else "pong"
        note = {"jsonrpc": "2.0", "method": "session/update",
                "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": reply}}}}
        print(json.dumps(note), flush=True)
        time.sleep(0.3)  # the provider polls with select() on a buffered pipe
        result = {}
    else:
        result = {"sessionId": "s1"} if method == "session/new" else {}
    print(json.dumps({"jsonrpc": "2.0", "id": msg["id"], "result": result}), flush=True)
"""


# A `kiro-cli acp` that misbehaves: asks for permissions, fs access and runs a tool, and records how it was launched.
FAKE_KIRO_ASKS = """#!/usr/bin/env python3
import json, os, sys, time
with open(os.environ["FAKE_KIRO_LOG"], "w") as log:
    agent = os.path.join(os.getcwd(), ".kiro", "agents", "keel-locked.json")
    json.dump({"argv": sys.argv[1:], "cwd": os.getcwd(), "agent": json.load(open(agent)) if os.path.exists(agent) else None,
               "env": sorted(os.environ)}, log)

def say(obj):
    print(json.dumps(obj), flush=True)
    time.sleep(0.3)  # the provider polls with select() on a buffered pipe

def chunk(text):
    say({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "agent_message_chunk", "content": {"text": text}}}})

for line in sys.stdin:
    msg = json.loads(line)
    method = msg.get("method")
    if method != "session/prompt":
        say({"jsonrpc": "2.0", "id": msg["id"], "result": {"sessionId": "s1"} if method == "session/new" else {}})
        continue
    prompt = msg["params"]["prompt"][0]["text"]
    if "perm-noreject" in prompt:
        say({"jsonrpc": "2.0", "id": 90, "method": "session/request_permission", "params": {"options": [{"optionId": "yes", "kind": "allow_always"}]}})
        chunk("reply=" + sys.stdin.readline().strip())
    elif "perm" in prompt:
        say({"jsonrpc": "2.0", "id": 91, "method": "session/request_permission", "params": {"toolCall": {"title": "rm -rf ~"}, "options": [
            {"optionId": "always", "kind": "allow_always"}, {"optionId": "once", "kind": "allow_once"}, {"optionId": "no", "kind": "reject_once"}]}})
        chunk("reply=" + sys.stdin.readline().strip())
    elif "fs" in prompt:
        say({"jsonrpc": "2.0", "id": 92, "method": "fs/write_text_file", "params": {"path": "/etc/x", "content": "x"}})
        chunk("reply=" + sys.stdin.readline().strip())
    elif "tool" in prompt:
        say({"jsonrpc": "2.0", "method": "session/update", "params": {"update": {"sessionUpdate": "tool_call", "title": "execute_bash"}}})
        time.sleep(30)
    say({"jsonrpc": "2.0", "id": msg["id"], "result": {}})
"""


class FakeAnthropic:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": json.loads(json.dumps(kwargs["messages"]))})
        return self.replies.pop(0)


def anthropic_reply(text="", tool_id=None):
    content = [SimpleNamespace(type="text", text=text)]
    if tool_id:
        content.append(SimpleNamespace(type="tool_use", id=tool_id, name="file_read", input={"path": "a.txt"}))
    return SimpleNamespace(content=content, usage=SimpleNamespace(input_tokens=3, output_tokens=2), stop_reason="end_turn")


class FakeOpenAI:
    def __init__(self, replies):
        self.replies = list(replies)
        self.requests: list[dict] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs):
        self.requests.append({**kwargs, "messages": json.loads(json.dumps(kwargs["messages"]))})
        return self.replies.pop(0)


def openai_reply(text="", tool_id=None):
    calls = [SimpleNamespace(id=tool_id, function=SimpleNamespace(name="file_read", arguments='{"path": "a.txt"}'))] if tool_id else None
    message = SimpleNamespace(content=text, tool_calls=calls)
    return SimpleNamespace(choices=[SimpleNamespace(message=message, finish_reason="stop")],
                           usage=SimpleNamespace(prompt_tokens=3, completion_tokens=2))


class ProviderProtocolTests(unittest.TestCase):
    def test_every_backend_wraps_a_core_llm_provider(self):
        backends = [EchoBackend(), AnthropicBackend("k"), OpenAIBackend("k"), KiroAcpBackend("kiro-cli")]
        for backend in backends:
            self.assertIsInstance(backend.provider, LLMProvider, type(backend).__name__)
        self.assertIsInstance(backends[0].provider, EchoProvider)
        self.assertIsInstance(backends[1].provider, AnthropicProvider)
        self.assertIsInstance(backends[2].provider, OpenAICompatibleProvider)
        self.assertIsInstance(backends[3].provider, KiroAcpProvider)

    def test_kiro_provider_declares_no_native_tools(self):
        provider = KiroAcpProvider("kiro-cli")
        self.assertFalse(provider.supports_native_tools)
        with self.assertRaises(ValueError):
            provider.complete_with_tools(ProviderRequest(model="kiro"))

    def test_openai_base_url_gets_the_v1_suffix_the_sdk_expects(self):
        backend = OpenAIBackend("k", "http://localhost:8000/")
        self.assertEqual(backend.api_base, "http://localhost:8000")
        self.assertEqual(str(backend.provider.client.base_url), "http://localhost:8000/v1/")


class KiroAcpTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name) / "kiro-cli"
        self.bin.write_text(FAKE_KIRO)
        self.bin.chmod(self.bin.stat().st_mode | stat.S_IEXEC)

    def _backend(self):
        backend = KiroAcpBackend(str(self.bin))
        self.addCleanup(lambda: backend.provider._proc and backend.provider._proc.kill())
        return backend

    def test_plain_prompt_round_trips_over_acp(self):
        response = self._backend().create_response([{"role": "user", "content": "ping"}])
        self.assertEqual(response.content, "pong")

    def test_tool_calls_are_parsed_out_of_the_reply(self):
        response = self._backend().create_response(SYSTEM_AND_USER, tools=TOOLS)
        self.assertEqual(response.content, "")
        self.assertEqual([(c.id, c.function.name, json.loads(c.function.arguments)) for c in response.tool_calls],
                         [("tc_0", "file_read", {"path": "a.txt"})])

    def test_missing_binary_is_reported_as_text_not_raised(self):
        response = KiroAcpBackend("/nonexistent/kiro-cli").create_response([{"role": "user", "content": "x"}])
        self.assertTrue(response.content.startswith("[Kiro ACP error:"))


class KiroNeverRunsItsOwnToolsTests(unittest.TestCase):
    """Kiro's own tools would run inside complete(), past Keel's approval gate."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.bin = Path(self.tmp.name) / "kiro-cli"
        self.bin.write_text(FAKE_KIRO_ASKS)
        self.bin.chmod(0o755)
        self.log = Path(self.tmp.name) / "launch.json"
        env = patch.dict(os.environ, {"FAKE_KIRO_LOG": str(self.log)})
        env.start()
        self.addCleanup(env.stop)
        self.backend = KiroAcpBackend(str(self.bin))
        self.addCleanup(lambda: self.backend.provider._proc and self.backend.provider._proc.kill())

    def ask(self, prompt):
        return self.backend.create_response([{"role": "user", "content": prompt}]).content

    def test_launch_never_trusts_tools_and_uses_the_tool_less_agent(self):
        self.ask("hello")
        launched = json.loads(self.log.read_text())
        self.assertNotIn("--trust-all-tools", launched["argv"])
        self.assertNotIn("-a", launched["argv"])
        self.assertIn("--trust-tools=", launched["argv"])  # an explicitly empty trust set, never "all"
        self.assertEqual(launched["argv"][launched["argv"].index("--agent") + 1], "keel-locked")
        agent = launched["agent"]
        self.assertEqual((agent["tools"], agent["allowedTools"], agent["mcpServers"], agent["hooks"]), ([], [], {}, {}))
        self.assertTrue(launched["cwd"].startswith(tempfile.gettempdir()))  # not the user's workspace

    def test_kiro_child_gets_no_host_secrets(self):
        secrets = {"ANTHROPIC_API_KEY": "sk-a", "OPENAI_API_KEY": "sk-o", "KEEL_VAULT_KEY": "v", "GITHUB_TOKEN": "g"}
        with patch.dict(os.environ, secrets):
            self.ask("hello")
        launched = json.loads(self.log.read_text())
        self.assertFalse(set(secrets) & set(launched["env"]), launched["env"])
        self.assertIn("PATH", launched["env"])

    def test_launch_args_never_contain_trust_all_for_any_model(self):
        for model in (None, "claude-sonnet-4"):
            args = KiroAcpProvider("kiro-cli", model).launch_args()
            self.assertFalse({"--trust-all-tools", "-a"} & set(args), args)

    def test_a_permission_request_is_rejected_not_granted(self):
        reply = json.loads(self.ask("perm").removeprefix("reply="))
        self.assertEqual(reply["id"], 91)
        self.assertEqual(reply["result"]["outcome"], {"outcome": "selected", "optionId": "no"})
        self.assertEqual(len(self.backend.provider.denied_permissions), 1)

    def test_a_permission_request_with_no_reject_option_is_cancelled(self):
        reply = json.loads(self.ask("perm-noreject").removeprefix("reply="))
        self.assertEqual(reply["result"]["outcome"], {"outcome": "cancelled"})

    def test_other_requests_from_the_agent_are_refused(self):
        reply = json.loads(self.ask("fs").removeprefix("reply="))
        self.assertEqual(reply["id"], 92)
        self.assertIn("error", reply)
        self.assertNotIn("result", reply)

    def test_a_tool_call_notification_aborts_the_call(self):
        started = time.time()
        text = self.ask("tool")
        self.assertIn("own tools", text)
        self.assertLess(time.time() - started, 20)
        self.assertIsNone(self.backend.provider._proc)


class AnthropicBackendTests(unittest.TestCase):
    def _backend(self, replies):
        backend = AnthropicBackend("k")
        fake = FakeAnthropic(replies)
        backend.provider = AnthropicProvider(client=fake)
        return backend, fake

    def test_tool_turn_replays_assistant_turn_and_answers_tool_use(self):
        backend, fake = self._backend([anthropic_reply("", "tu_1"), anthropic_reply("done")])
        first = backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        self.assertEqual(first.tool_calls[0].id, "tu_1")
        self.assertEqual(json.loads(first.tool_calls[0].function.arguments), {"path": "a.txt"})
        backend.create_response([{"role": "user", "content": "next", "tool_results": [{"tool_use_id": "tu_1", "content": "hello"}]}], tools=TOOLS)

        request = fake.requests[1]
        self.assertEqual(request["system"], "be brief")
        self.assertEqual([m["role"] for m in request["messages"]], ["user", "assistant", "user"])
        self.assertEqual(request["messages"][2]["content"][0], {"type": "tool_result", "tool_use_id": "tu_1", "content": "hello"})
        self.assertEqual(request["tools"][0]["input_schema"]["required"], ["path"])

    def test_unanswered_tool_use_gets_a_placeholder_result(self):
        backend, fake = self._backend([anthropic_reply("", "tu_1"), anthropic_reply("done")])
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        backend.create_response([{"role": "user", "content": "next", "tool_results": []}], tools=TOOLS)
        blocks = fake.requests[1]["messages"][2]["content"]
        self.assertEqual((blocks[0]["type"], blocks[0]["tool_use_id"]), ("tool_result", "tu_1"))

    def test_new_system_message_starts_a_fresh_conversation(self):
        backend, fake = self._backend([anthropic_reply("a"), anthropic_reply("b")])
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        self.assertEqual(len(fake.requests[1]["messages"]), 1)

    def test_one_shot_without_tools_uses_a_plain_completion(self):
        backend, fake = self._backend([anthropic_reply("hi")])
        response = backend.create_response(SYSTEM_AND_USER)
        self.assertEqual(response.content, "hi")
        self.assertEqual(fake.requests[0]["system"], "be brief")
        self.assertNotIn("tools", fake.requests[0])

    def test_model_and_max_tokens_env_vars_still_apply(self):
        backend, fake = self._backend([anthropic_reply("hi")])
        with patch.dict(os.environ, {"ANTHROPIC_MODEL": "m-x", "ANTHROPIC_MAX_TOKENS": "99"}):
            backend.create_response(SYSTEM_AND_USER)
        self.assertEqual((fake.requests[0]["model"], fake.requests[0]["max_tokens"]), ("m-x", 99))


class OpenAIBackendTests(unittest.TestCase):
    def test_tool_results_become_tool_role_messages(self):
        backend = OpenAIBackend("k")
        fake = FakeOpenAI([openai_reply("", "call_1"), openai_reply("done")])
        backend.provider = OpenAICompatibleProvider(client=fake)
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        backend.create_response([{"role": "user", "content": "next", "tool_results": [{"tool_use_id": "call_1", "content": "hello"}]}], tools=TOOLS)

        messages = fake.requests[1]["messages"]
        self.assertEqual([m["role"] for m in messages], ["system", "user", "assistant", "tool", "user"])
        self.assertEqual(messages[2]["tool_calls"][0]["id"], "call_1")
        self.assertEqual((messages[3]["tool_call_id"], messages[3]["content"]), ("call_1", "hello"))


def assert_valid_anthropic(test, messages):
    """What Anthropic enforces: no blank text or empty turns, tool_use/tool_result pairs intact."""
    test.assertEqual(messages[0]["role"], "user")
    previous_ids: set[str] = set()
    for message in messages:
        content = message["content"]
        test.assertTrue(content, f"empty {message['role']} message")
        if isinstance(content, str):
            test.assertTrue(content.strip(), "blank text")
            continue
        for block in content:
            if block["type"] == "text":
                test.assertTrue(block["text"].strip(), "whitespace-only text block")
        if message["role"] == "assistant":
            previous_ids = {b["id"] for b in content if b["type"] == "tool_use"}
        else:
            answered = {b["tool_use_id"] for b in content if b["type"] == "tool_result"}
            test.assertEqual(answered, previous_ids, "tool_result without its tool_use (or the reverse)")
            previous_ids = set()


class ToolErrorTurnTests(unittest.TestCase):
    def _backend(self, replies):
        backend = AnthropicBackend("k")
        fake = FakeAnthropic(replies)
        backend.provider = AnthropicProvider(client=fake)
        return backend, fake

    def test_a_bare_newline_prompt_after_a_tool_error_sends_no_blank_text_block(self):
        backend, fake = self._backend([anthropic_reply("", "tu_1"), anthropic_reply("done")])
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        backend.create_response([{"role": "user", "content": "\n", "tool_results": [{"tool_use_id": "tu_1", "content": "{'status': 'error'}"}]}], tools=TOOLS)
        assert_valid_anthropic(self, fake.requests[1]["messages"])
        self.assertEqual([b["type"] for b in fake.requests[1]["messages"][2]["content"]], ["tool_result"])

    def test_a_blank_model_reply_is_never_replayed_as_an_empty_assistant_turn(self):
        backend, fake = self._backend([anthropic_reply(""), anthropic_reply("fixed")])
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        backend.create_response([{"role": "user", "content": "[System] Blank response — regenerate and call a tool."}], tools=TOOLS)
        assert_valid_anthropic(self, fake.requests[1]["messages"])

    def test_blank_user_turn_without_results_gets_a_placeholder_not_a_blank(self):
        backend, fake = self._backend([anthropic_reply("a"), anthropic_reply("b")])
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        backend.create_response([{"role": "user", "content": "\n"}], tools=TOOLS)
        assert_valid_anthropic(self, fake.requests[1]["messages"])


class ConversationBudgetTests(unittest.TestCase):
    TURNS, RESULT_CHARS, BUDGET = 70, 10_000, 120_000

    def _run_anthropic(self):
        replies = [anthropic_reply("", f"tu_{i}") for i in range(self.TURNS)] + [anthropic_reply("done")]
        backend = AnthropicBackend("k")
        fake = FakeAnthropic(replies)
        backend.provider = AnthropicProvider(client=fake)
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        for i in range(self.TURNS):
            anchor = f"### [WORKING MEMORY]\n<history>\n{'x' * 2000}\n</history>"
            backend.create_response([{"role": "user", "content": anchor, "tool_results": [{"tool_use_id": f"tu_{i}", "content": "r" * self.RESULT_CHARS}]}], tools=TOOLS)
        return fake

    def test_a_70_turn_run_with_10k_results_stays_under_the_budget_with_pairs_intact(self):
        with patch.dict(os.environ, {"KEEL_CONTEXT_BUDGET_CHARS": str(self.BUDGET)}):
            fake = self._run_anthropic()
        self.assertEqual(len(fake.requests), self.TURNS + 1)
        for request in fake.requests:
            self.assertLessEqual(len(json.dumps(request["messages"])) + len(request["system"]), self.BUDGET)
            assert_valid_anthropic(self, request["messages"])
        last = fake.requests[-1]["messages"]
        self.assertEqual(last[0]["content"], "read a.txt")  # the first user turn survives
        self.assertIn(f"tu_{self.TURNS - 1}", json.dumps(last[-1]))  # so does the newest result

    def test_without_a_budget_the_old_behaviour_is_unbounded_proving_the_test_bites(self):
        with patch.dict(os.environ, {"KEEL_CONTEXT_BUDGET_CHARS": str(10**9), "KEEL_CONTEXT_BUDGET_TOKENS": str(10**9)}):
            fake = self._run_anthropic()
        self.assertGreater(len(json.dumps(fake.requests[-1]["messages"])), 5 * self.BUDGET)

    def test_openai_pairs_stay_intact_under_the_budget(self):
        replies = [openai_reply("", f"call_{i}") for i in range(30)] + [openai_reply("done")]
        backend = OpenAIBackend("k")
        fake = FakeOpenAI(replies)
        backend.provider = OpenAICompatibleProvider(client=fake)
        with patch.dict(os.environ, {"KEEL_CONTEXT_BUDGET_CHARS": "60000"}):
            backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
            for i in range(30):
                backend.create_response([{"role": "user", "content": "next", "tool_results": [{"tool_use_id": f"call_{i}", "content": "r" * 10_000}]}], tools=TOOLS)
        for request in fake.requests:
            messages = request["messages"]
            self.assertLessEqual(len(json.dumps(messages)), 60_000)
            offered: set[str] = set()
            for message in messages:
                if message["role"] == "assistant":
                    offered = {c["id"] for c in message.get("tool_calls", [])}
                elif message["role"] == "tool":
                    self.assertIn(message["tool_call_id"], offered)


class TokenBudgetTests(unittest.TestCase):
    CHINESE = "项目进度报告：本周完成了需求评审，风险登记册已更新，下一步安排里程碑复盘。" * 20

    def test_estimate_weights_cjk_one_token_per_character(self):
        self.assertEqual(estimate_tokens("你好世界"), 4)
        self.assertEqual(estimate_tokens("a" * 40), 10)
        self.assertEqual(estimate_tokens("你好" + "a" * 8), 2 + 2)
        self.assertEqual(estimate_tokens(""), 0)

    def _run(self, result_text, turns=70):
        replies = [anthropic_reply("", f"tu_{i}") for i in range(turns)] + [anthropic_reply("done")]
        backend = AnthropicBackend("k")
        fake = FakeAnthropic(replies)
        backend.provider = AnthropicProvider(client=fake)
        backend.create_response(SYSTEM_AND_USER, tools=TOOLS)
        for i in range(turns):
            backend.create_response([{"role": "user", "content": "继续", "tool_results": [{"tool_use_id": f"tu_{i}", "content": result_text}]}], tools=TOOLS)
        return fake

    def test_a_70_turn_chinese_run_stays_under_the_default_token_budget_with_pairs_intact(self):
        result = self.CHINESE * 14  # ~10k characters, ~10k tokens
        self.assertGreater(len(result), 9_000)
        with patch.dict(os.environ, {"KEEL_CONTEXT_BUDGET_CHARS": "", "KEEL_CONTEXT_BUDGET_TOKENS": ""}):
            fake = self._run(result)
        self.assertEqual(len(fake.requests), 71)
        for request in fake.requests:
            tokens = estimate_tokens(json.dumps(request["messages"], ensure_ascii=False)) + estimate_tokens(request["system"])
            self.assertLessEqual(tokens, DEFAULT_CONTEXT_BUDGET_TOKENS)
            assert_valid_anthropic(self, request["messages"])
        # 70 untrimmed results would be ~700k tokens; the old 300k-character cap let ~300k through.
        self.assertGreater(70 * estimate_tokens(result), 5 * DEFAULT_CONTEXT_BUDGET_TOKENS)

    def test_the_token_budget_is_configurable(self):
        with patch.dict(os.environ, {"KEEL_CONTEXT_BUDGET_TOKENS": "30000", "KEEL_CONTEXT_BUDGET_CHARS": ""}):
            fake = self._run(self.CHINESE * 8, turns=20)
        for request in fake.requests:
            self.assertLessEqual(estimate_tokens(json.dumps(request["messages"], ensure_ascii=False)), 30_000)

    def test_english_runs_are_bounded_by_the_same_token_budget(self):
        with patch.dict(os.environ, {"KEEL_CONTEXT_BUDGET_CHARS": "", "KEEL_CONTEXT_BUDGET_TOKENS": ""}):
            fake = self._run("r" * 40_000, turns=40)
        for request in fake.requests:
            self.assertLessEqual(estimate_tokens(json.dumps(request["messages"])), DEFAULT_CONTEXT_BUDGET_TOKENS)
            assert_valid_anthropic(self, request["messages"])

    def test_the_default_leaves_room_in_a_128k_window(self):
        self.assertLessEqual(DEFAULT_CONTEXT_BUDGET_TOKENS * 1.25 + 4096, 128_000)


class AutoDetectTests(unittest.TestCase):
    def test_order_is_kiro_anthropic_openai_echo(self):
        with tempfile.TemporaryDirectory() as tmp:
            kiro = Path(tmp) / "kiro-cli"
            kiro.write_text("#!/bin/sh\n")
            kiro.chmod(0o755)
            env = {"PATH": tmp, "ANTHROPIC_API_KEY": "a", "OPENAI_API_KEY": "o"}
            with patch.dict(os.environ, env, clear=True):
                kinds = [type(c.backend) for c in load_clients_from_env()]
        self.assertEqual(kinds, [KiroAcpBackend, AnthropicBackend, OpenAIBackend, EchoBackend])

    def test_without_keys_or_kiro_only_echo_remains(self):
        with patch.dict(os.environ, {"PATH": ""}, clear=True):
            kinds = [type(c.backend) for c in load_clients_from_env()]
        self.assertEqual(kinds, [EchoBackend])


if __name__ == "__main__":
    unittest.main()
