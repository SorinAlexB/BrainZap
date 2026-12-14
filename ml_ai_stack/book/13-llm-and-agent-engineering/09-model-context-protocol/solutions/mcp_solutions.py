"""Reference solutions for the chapter 13.9 exercises.

Exercise 5 (written). A remote server shared by many users should use
Streamable HTTP, not stdio. stdio means the host launches the server as its
own child process on the same machine, so there is one server process per
user, it runs with that user's local permissions, and nothing is reachable over
the network. A shared service needs a network endpoint, per-user sessions
(the Mcp-Session-Id header) and authorization (OAuth 2.1 in the HTTP
transport); stdio offers none of these. Conversely, a tool that reads the
user's local files is best on stdio: no open port, no credentials to manage.
"""
from __future__ import annotations

import base64
import json

from mcp_jsonrpc import (INVALID_REQUEST, MCPServer, make_error)


def classify_message(msg: dict) -> str:
    """Exercise 1: 'request', 'notification', 'result', 'error' or 'invalid'."""
    if not isinstance(msg, dict) or msg.get("jsonrpc") != "2.0":
        return "invalid"
    has_method, has_id = "method" in msg, "id" in msg
    if has_method:
        return "request" if has_id else "notification"
    if has_id and ("result" in msg) != ("error" in msg):
        return "result" if "result" in msg else "error"
    return "invalid"


def paginate(items: list, cursor: str | None, page_size: int) -> tuple[list, str | None]:
    """Exercise 2: return (page, next_cursor). The cursor is opaque to the
    client: here, the base64 of the next offset. None means no more pages."""
    if page_size < 1:
        raise ValueError("page_size must be >= 1")
    start = 0 if cursor is None else int(base64.urlsafe_b64decode(cursor.encode()).decode())
    if start < 0 or start > len(items):
        raise ValueError("invalid cursor")
    end = start + page_size
    nxt = base64.urlsafe_b64encode(str(end).encode()).decode() if end < len(items) else None
    return items[start:end], nxt


def register_temperature_tool(server: MCPServer) -> None:
    """Exercise 3: add celsius_to_fahrenheit(celsius: number) -> text."""
    @server.tool("celsius_to_fahrenheit", "Convert a temperature from Celsius to Fahrenheit.", {
        "type": "object",
        "properties": {"celsius": {"type": "number"}},
        "required": ["celsius"],
        "additionalProperties": False,
    })
    def c_to_f(celsius):
        return f"{celsius * 9 / 5 + 32:g}"


def handle_batch(server: MCPServer, payload: str) -> str | None:
    """Exercise 4: JSON-RPC 2.0 batch handling, as the base spec defines it.

    - an empty array is one Invalid Request error (not an array of errors);
    - each element is handled on its own; a non-object element gets its own
      Invalid Request error;
    - notifications produce nothing; if nothing is left, return None.
    (MCP itself removed batch support in its 2025-06-18 revision.)
    """
    data = json.loads(payload)
    if not isinstance(data, list):
        reply = server.handle(data)
        return None if reply is None else json.dumps(reply)
    if not data:
        return json.dumps(make_error(None, INVALID_REQUEST, "empty batch"))
    replies = [r for r in (server.handle(m) for m in data) if r is not None]
    return json.dumps(replies) if replies else None
