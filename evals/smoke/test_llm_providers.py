"""Keel's model layer on fei2-agent-core: provider conformance, tool-turn replay, auto-detect order."""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))

from fei2_agent_core.llm import AnthropicProvider, EchoProvider, LLMProvider, OpenAICompatibleProvider, ProviderRequest

from core.kiro_acp import KiroAcpProvider
from core.llm_client import AnthropicBackend, EchoBackend, KiroAcpBackend, OpenAIBackend, load_clients_from_env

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
