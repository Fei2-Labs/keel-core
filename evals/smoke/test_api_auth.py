"""The local HTTP API needs the per-install bearer token on every route and no longer allows any origin."""
from __future__ import annotations

import os
import queue
import stat
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(ROOT))
# Before the API's first request: the gate reads the token once, and must not touch the real config dir.
TOKEN = "k" * 43
os.environ["KEEL_API_TOKEN"] = TOKEN
os.environ.setdefault("KEEL_DATA_DIR", tempfile.mkdtemp(prefix="keel-api-test-"))

from starlette.testclient import TestClient  # noqa: E402

from api import server  # noqa: E402
from core import config  # noqa: E402

AUTH = {"Authorization": f"Bearer {TOKEN}"}
ROUTES = [("GET", "/health"), ("GET", "/config"), ("GET", "/projects"), ("GET", "/skills"), ("POST", "/chat"), ("GET", "/docs")]


class ApiAuthTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)

    def test_every_route_rejects_a_missing_or_wrong_token(self):
        for method, path in ROUTES:
            for headers in ({}, {"Authorization": "Bearer wrong"}, {"Authorization": TOKEN}):
                response = self.client.request(method, path, headers=headers, json={"message": "x"} if method == "POST" else None)
                self.assertEqual(response.status_code, 401, f"{method} {path} {headers}")

    def test_the_right_token_is_accepted(self):
        response = self.client.get("/health", headers=AUTH)
        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["status"], "ok")

    def test_an_unauthenticated_chat_never_reaches_the_runtime(self):
        reached: list = []
        with patch.object(server, "_get_runtime", lambda: reached.append(1)):
            self.client.post("/chat", json={"message": "/approve abc123"})
        self.assertEqual(reached, [])

    def test_slash_commands_are_not_prefixed_with_the_project(self):
        sent: list[str] = []

        class Runtime:
            def put_task(self, query, source="user", images=None):
                sent.append((query, source))
                out: queue.Queue = queue.Queue()
                out.put({"done": "ok"})
                return out

        with patch.object(server, "_get_runtime", lambda: Runtime()):
            self.client.post("/chat", headers=AUTH, json={"message": "/approve abc123", "project": "alpha"})
            self.client.post("/chat", headers=AUTH, json={"message": "hello", "project": "alpha"})
        self.assertEqual(sent, [("/approve abc123", "api"), ("[Active project: alpha] hello", "api")])


class CorsTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app)

    def preflight(self, origin):
        return self.client.options("/chat", headers={
            "Origin": origin, "Access-Control-Request-Method": "POST", "Access-Control-Request-Headers": "authorization,content-type",
        })

    def test_desktop_and_dev_origins_are_allowed(self):
        for origin in ("tauri://localhost", "http://tauri.localhost", "http://localhost:1420"):
            response = self.preflight(origin)
            self.assertEqual(response.headers.get("access-control-allow-origin"), origin, origin)

    def test_other_origins_get_no_cors_grant(self):
        for origin in ("http://evil.example", "http://localhost:3000", "null"):
            self.assertIsNone(self.preflight(origin).headers.get("access-control-allow-origin"), origin)
        response = self.client.get("/health", headers={"Origin": "http://evil.example", **AUTH})
        self.assertIsNone(response.headers.get("access-control-allow-origin"))

    def test_a_401_still_carries_cors_headers_for_an_allowed_origin(self):
        response = self.client.get("/health", headers={"Origin": "tauri://localhost"})
        self.assertEqual(response.status_code, 401)
        self.assertEqual(response.headers.get("access-control-allow-origin"), "tauri://localhost")

    def test_extra_origins_come_from_the_environment(self):
        with patch.dict(os.environ, {"KEEL_API_CORS_ORIGINS": "http://localhost:5173, https://ui.example"}):
            self.assertIn("https://ui.example", server.cors_origins())
        self.assertNotIn("*", server.cors_origins())


class TokenFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name) / "cfg"
        for patcher in (
            patch.object(config, "CONFIG_DIR", self.dir),
            patch.object(config, "API_TOKEN_PATH", self.dir / "api_token"),
            patch.dict(os.environ, {"KEEL_API_TOKEN": ""}),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def test_created_once_random_long_and_private(self):
        first = config.get_api_token()
        self.assertGreaterEqual(len(first), 32)
        self.assertEqual(config.get_api_token(), first)
        mode = stat.S_IMODE((self.dir / "api_token").stat().st_mode)
        if os.name == "posix":
            self.assertEqual(mode & 0o077, 0, oct(mode))
        self.assertEqual(list(self.dir.glob("*.tmp")), [])

    def test_two_installs_get_different_tokens(self):
        a = config.get_api_token()
        (self.dir / "api_token").unlink()
        self.assertNotEqual(config.get_api_token(), a)

    def test_a_too_short_or_group_readable_file_is_repaired(self):
        self.dir.mkdir()
        path = self.dir / "api_token"
        path.write_text("short")
        token = config.get_api_token()
        self.assertGreaterEqual(len(token), 32)
        path.chmod(0o644)
        self.assertEqual(config.get_api_token(), token)
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(path.stat().st_mode) & 0o077, 0)

    def test_env_override_wins(self):
        with patch.dict(os.environ, {"KEEL_API_TOKEN": "e" * 40}):
            self.assertEqual(config.get_api_token(), "e" * 40)
        self.assertFalse((self.dir / "api_token").exists())


if __name__ == "__main__":
    unittest.main()
