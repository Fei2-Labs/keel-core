"""Smoke tests for the Streamable HTTP MCP transport (mcp_http.py) and the unchanged stdio entrypoint."""
from __future__ import annotations

import json
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
# Before core.memory is imported: keep the tests away from the real ~/Keel.
os.environ.setdefault("KEEL_DATA_DIR", tempfile.mkdtemp(prefix="keel-mcp-test-"))

from starlette.testclient import TestClient  # noqa: E402

from mcp_http import BearerGate, build_app  # noqa: E402

TOKEN = "t" * 40
HEADERS = {
    "Authorization": f"Bearer {TOKEN}",
    "Accept": "application/json, text/event-stream",
    "Content-Type": "application/json",
}


def rpc(client, method, params=None, headers=HEADERS, id_=1):
    return client.post("/mcp", headers=headers, content=json.dumps({"jsonrpc": "2.0", "id": id_, "method": method, "params": params or {}}))


def body(resp):
    text = resp.text
    m = re.search(r"^data: (.*)$", text, re.M)  # tolerate an SSE-framed reply
    return json.loads(m.group(1) if m else text)


class McpHttpTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Entering the client runs the app's lifespan (the MCP session manager starts there).
        cls.client = TestClient(build_app(TOKEN), base_url="http://127.0.0.1:18735")
        cls.client.__enter__()

    @classmethod
    def tearDownClass(cls):
        cls.client.__exit__(None, None, None)

    def test_missing_or_wrong_token_is_401_with_challenge(self):
        for headers in ({k: v for k, v in HEADERS.items() if k != "Authorization"}, {**HEADERS, "Authorization": "Bearer nope"}, {**HEADERS, "Authorization": f"Basic {TOKEN}"}):
            r = rpc(self.client, "initialize", headers=headers)
            self.assertEqual(r.status_code, 401)
            self.assertEqual(r.headers.get("www-authenticate"), "Bearer")
            self.assertNotIn(TOKEN, r.text)

    def test_initialize(self):
        r = rpc(self.client, "initialize", {"protocolVersion": "2025-03-26", "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})
        self.assertEqual(r.status_code, 200)
        result = body(r)["result"]
        self.assertEqual(result["serverInfo"]["name"], "keel")

    def test_tools_list_matches_the_stdio_server(self):
        r = rpc(self.client, "tools/list")
        names = {t["name"] for t in body(r)["result"]["tools"]}
        from mcp_server import mcp
        import asyncio
        expected = {t.name for t in asyncio.run(mcp.list_tools())}
        self.assertEqual(names, expected)
        self.assertIn("keel_list_projects", names)
        self.assertIn("keel_search_memory", names)

    def test_read_tool_call(self):
        r = rpc(self.client, "tools/call", {"name": "keel_list_projects", "arguments": {}})
        result = body(r)["result"]
        self.assertFalse(result.get("isError"))
        self.assertTrue(result["content"][0]["text"])

    def test_failed_attempts_are_rate_limited(self):
        gate = BearerGate(lambda *a: None, TOKEN)
        client = TestClient(gate)
        codes = [client.post("/mcp", headers={"Authorization": "Bearer bad"}).status_code for _ in range(25)]
        self.assertEqual(codes[0], 401)
        self.assertEqual(codes[-1], 429)

    def test_short_token_refused(self):
        with self.assertRaises(ValueError):
            BearerGate(lambda *a: None, "short")


class StdioEntrypointTests(unittest.TestCase):
    def test_stdio_entrypoint_still_present(self):
        src = (ROOT / "mcp_server.py").read_text(encoding="utf-8")
        self.assertIn('mcp.run(transport="stdio")', src)


if __name__ == "__main__":
    unittest.main()
