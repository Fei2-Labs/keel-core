"""Kiro ACP provider — JSON-RPC over stdin/stdout of `kiro-cli acp`.

Implements the `fei2_agent_core.llm.LLMProvider` protocol so the rest of Keel can treat it
like any core provider. It has no native tool use (`supports_native_tools = False`): the
caller embeds tool schemas in the prompt and parses `<tool_call>` blocks from the reply
(see `core.llm_client`). Keeps one persistent ACP process + session across calls.

The core has no equivalent of this provider; it is a candidate to contribute upstream.
"""
from __future__ import annotations

import json
import os
import select
import subprocess
import time

from fei2_agent_core.llm import ProviderRequest, ProviderResponse, Usage

RPC_TIMEOUT_SECONDS = 120


class KiroSessionError(RuntimeError):
    """The ACP process started but did not hand back a session."""


class KiroAcpProvider:
    name = "kiro-acp"
    supports_native_tools = False

    def __init__(self, kiro_bin: str = "kiro-cli", kiro_model: str | None = None):
        self.kiro_bin = kiro_bin
        self.kiro_model = kiro_model
        self._proc = None
        self._session_id = ""
        self._rpc_id = 0

    def complete(self, request: ProviderRequest) -> ProviderResponse:
        try:
            self._ensure_session()
            if not self._session_id:
                raise KiroSessionError("Kiro ACP session failed.")
            # Fire prompt RPC without waiting — chunks arrive before the response
            self._rpc_id += 1
            prompt_rpc_id = self._rpc_id
            req = json.dumps({"jsonrpc": "2.0", "id": prompt_rpc_id, "method": "session/prompt", "params": {
                "sessionId": self._session_id,
                "prompt": [{"type": "text", "text": request.prompt}],
            }})
            self._proc.stdin.write(req + "\n")
            self._proc.stdin.flush()
            text = self._drain_response(prompt_rpc_id)
        except Exception:
            self._proc = None
            self._session_id = ""
            raise
        return ProviderResponse(text=text, usage=Usage(), model=request.model or self.kiro_model or "kiro")

    def complete_with_tools(self, request: ProviderRequest) -> ProviderResponse:
        raise ValueError("kiro-acp has no native tool use; embed tools in the prompt and call complete()")

    def _ensure_session(self):
        if self._proc and self._proc.poll() is None and self._session_id:
            return
        if self._proc:
            try:
                self._proc.stdin.close()
            except Exception:
                pass
            try:
                self._proc.kill()
            except Exception:
                pass
        args = [self.kiro_bin, "acp", "--trust-all-tools"]
        if self.kiro_model:
            args.extend(["--model", self.kiro_model])
        self._proc = subprocess.Popen(
            args, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True,
        )
        self._rpc_id = 0
        self._send("initialize", {
            "protocolVersion": 1, "clientCapabilities": {},
            "clientInfo": {"name": "keel", "title": "Keel", "version": "0.1.0"},
        })
        result = self._send("session/new", {"cwd": os.getcwd(), "mcpServers": []})
        self._session_id = result.get("sessionId", "") if isinstance(result, dict) else ""

    def _send(self, method: str, params: dict) -> dict | None:
        self._rpc_id += 1
        target_id = self._rpc_id
        req = json.dumps({"jsonrpc": "2.0", "id": target_id, "method": method, "params": params})
        self._proc.stdin.write(req + "\n")
        self._proc.stdin.flush()
        deadline = time.time() + RPC_TIMEOUT_SECONDS
        while time.time() < deadline:
            if select.select([self._proc.stdout], [], [], 0.5)[0]:
                line = self._proc.stdout.readline().strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if msg.get("id") == target_id:
                    if "error" in msg:
                        raise RuntimeError(msg["error"].get("message", "ACP error"))
                    return msg.get("result")
        return None

    def _drain_response(self, prompt_rpc_id: int) -> str:
        """Read chunks until the prompt RPC response arrives."""
        parts: list[str] = []
        deadline = time.time() + RPC_TIMEOUT_SECONDS
        while time.time() < deadline:
            if select.select([self._proc.stdout], [], [], 2.0)[0]:
                line = self._proc.stdout.readline().strip()
                if not line:
                    continue
                try:
                    msg = json.loads(line)
                except json.JSONDecodeError:
                    continue
                # RPC response = streaming is done
                if msg.get("id") == prompt_rpc_id:
                    break
                if "method" in msg and "id" not in msg:
                    update = msg.get("params", {}).get("update", msg.get("params", {}))
                    kind = update.get("sessionUpdate") or ""
                    if kind in ("agent_message_chunk", "AgentMessageChunk"):
                        text = update.get("content", {}).get("text", "")
                        if text:
                            parts.append(text)
        return "".join(parts)
