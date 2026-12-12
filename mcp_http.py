"""Keel MCP server over Streamable HTTP (for the MCP hub / ChatGPT).

Same tools as the stdio server in mcp_server.py (`python3 mcp_server.py` is unchanged); this only adds
the HTTP transport and a bearer-token gate in front of it.

    KEEL_MCP_TOKEN=<32+ chars> python3 mcp_http.py

Environment (values are never printed):
  KEEL_MCP_TOKEN          required, at least 32 characters. The hub sends it as `Authorization: Bearer`.
  KEEL_MCP_HOST           bind address, default 127.0.0.1 (use the Tailscale address to reach it from the hub).
  KEEL_MCP_PORT           default 18735.
  KEEL_MCP_ALLOWED_HOSTS  optional comma list of Host header values (e.g. "100.64.0.5:*"). Unset on a
                          non-loopback bind turns the SDK's Host check off; the bearer token still gates every call.
"""
from __future__ import annotations

import hmac
import json
import os
import sys
import time
from collections import defaultdict, deque

MIN_TOKEN_LENGTH = 32
FAILED_PER_MINUTE = 20  # per client address


class BearerGate:
    """ASGI middleware: constant-time token check before any MCP parsing; failed attempts are rate-limited."""

    def __init__(self, app, token: str):
        if len(token or "") < MIN_TOKEN_LENGTH:
            raise ValueError(f"KEEL_MCP_TOKEN must be at least {MIN_TOKEN_LENGTH} characters")
        self.app = app
        self._token = token.encode()
        self._failures: dict[str, deque] = defaultdict(deque)

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http":
            return await self.app(scope, receive, send)
        headers = {k.lower(): v for k, v in scope.get("headers", [])}
        auth = headers.get(b"authorization", b"")
        client = (scope.get("client") or ("?",))[0]
        scheme, _, supplied = auth.partition(b" ")
        ok = scheme.lower() == b"bearer" and hmac.compare_digest(supplied.strip(), self._token)
        if ok:
            return await self.app(scope, receive, send)

        now = time.monotonic()
        window = self._failures[client]
        while window and now - window[0] > 60:
            window.popleft()
        window.append(now)
        limited = len(window) > FAILED_PER_MINUTE
        status = 429 if limited else 401
        body = json.dumps({"error": "rate_limited" if limited else "unauthorized"}).encode()
        response_headers = [(b"content-type", b"application/json"), (b"content-length", str(len(body)).encode())]
        if not limited:
            response_headers.append((b"www-authenticate", b"Bearer"))
        await send({"type": "http.response.start", "status": status, "headers": response_headers})
        await send({"type": "http.response.body", "body": body})


def build_app(token: str, allowed_hosts: list[str] | None = None, host: str = "127.0.0.1"):
    """The Streamable HTTP ASGI app (endpoint `/mcp`) behind the bearer gate."""
    from mcp.server.transport_security import TransportSecuritySettings

    from mcp_server import mcp

    # Stateless + JSON replies: one request, one answer, nothing held between calls (what the hub expects).
    mcp.settings.stateless_http = True
    mcp.settings.json_response = True
    if allowed_hosts:
        mcp.settings.transport_security = TransportSecuritySettings(
            enable_dns_rebinding_protection=True, allowed_hosts=allowed_hosts, allowed_origins=[]
        )
    elif host not in ("127.0.0.1", "localhost", "::1"):
        mcp.settings.transport_security = TransportSecuritySettings(enable_dns_rebinding_protection=False)
    return BearerGate(mcp.streamable_http_app(), token)


def main() -> int:
    token = os.environ.get("KEEL_MCP_TOKEN", "")
    if len(token) < MIN_TOKEN_LENGTH:
        print(f"KEEL_MCP_TOKEN is missing or shorter than {MIN_TOKEN_LENGTH} characters; not starting.", file=sys.stderr)
        return 2
    host = os.environ.get("KEEL_MCP_HOST", "127.0.0.1")
    port = int(os.environ.get("KEEL_MCP_PORT", "18735"))
    allowed = [h.strip() for h in os.environ.get("KEEL_MCP_ALLOWED_HOSTS", "").split(",") if h.strip()]

    import uvicorn

    # One worker: tools write to the project files directly.
    uvicorn.run(build_app(token, allowed or None, host), host=host, port=port, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
