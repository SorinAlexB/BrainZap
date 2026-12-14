"""A minimal, MCP-style JSON-RPC 2.0 server and client over stdio pipes.

This is a teaching implementation of the core of the Model Context Protocol:
the initialize handshake, tools, resources and prompts, newline-delimited
JSON over stdin/stdout, and JSON-RPC error handling. It is not the official
SDK and leaves out pagination, subscriptions, sampling, cancellation and
authorization. Standard library only.
"""
from __future__ import annotations

import json
import re
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, IO

JSONRPC = "2.0"
# Protocol revisions this server understands, newest first.
SUPPORTED_VERSIONS = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

# Standard JSON-RPC 2.0 error codes.
PARSE_ERROR = -32700
INVALID_REQUEST = -32600
METHOD_NOT_FOUND = -32601
INVALID_PARAMS = -32602
INTERNAL_ERROR = -32603


# ---------------------------------------------------------------- messages

def make_request(req_id: int | str, method: str, params: dict | None = None) -> dict:
    """A request: has an id, so the receiver must answer it."""
    msg = {"jsonrpc": JSONRPC, "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def make_notification(method: str, params: dict | None = None) -> dict:
    """A notification: no id, so the receiver must not answer it."""
    msg = {"jsonrpc": JSONRPC, "method": method}
    if params is not None:
        msg["params"] = params
    return msg


def make_result(req_id: int | str | None, result: dict) -> dict:
    return {"jsonrpc": JSONRPC, "id": req_id, "result": result}


def make_error(req_id: int | str | None, code: int, message: str, data: Any = None) -> dict:
    err = {"code": code, "message": message}
    if data is not None:
        err["data"] = data
    return {"jsonrpc": JSONRPC, "id": req_id, "error": err}


def encode(msg: dict) -> str:
    """One message per line. json.dumps without indent never emits a raw newline."""
    return json.dumps(msg, separators=(",", ":")) + "\n"


# ----------------------------------------------------------- schema check

_JSON_TYPES = {
    "string": str, "integer": int, "number": (int, float),
    "boolean": bool, "object": dict, "array": list,
}


def validate_arguments(schema: dict, args: Any) -> list[str]:
    """Check args against a small JSON Schema subset: type object, properties
    with primitive types, required, additionalProperties false. Returns a list
    of problems (empty means valid)."""
    if not isinstance(args, dict):
        return ["arguments must be an object"]
    problems = []
    props = schema.get("properties", {})
    for name in schema.get("required", []):
        if name not in args:
            problems.append(f"missing required argument '{name}'")
    for name, value in args.items():
        if name not in props:
            if schema.get("additionalProperties", True) is False:
                problems.append(f"unexpected argument '{name}'")
            continue
        want = props[name].get("type")
        if want is None:
            continue
        py = _JSON_TYPES[want]
        # bool is a subclass of int in Python; JSON keeps them apart.
        if isinstance(value, bool) and want in ("integer", "number"):
            problems.append(f"'{name}' must be {want}, got boolean")
        elif not isinstance(value, py):
            problems.append(f"'{name}' must be {want}, got {type(value).__name__}")
    return problems


# ------------------------------------------------------------------ server

@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    func: Callable[..., Any]


@dataclass
class Resource:
    uri: str
    name: str
    text: str
    mime_type: str = "text/plain"
    description: str = ""


@dataclass
class Prompt:
    name: str
    description: str
    template: str                       # uses {arg} placeholders
    arguments: list[dict] = field(default_factory=list)


class MCPServer:
    """Answers MCP requests. Transport-agnostic: `handle` takes and returns dicts."""

    def __init__(self, name: str, version: str = "0.1.0", instructions: str = ""):
        self.name, self.version, self.instructions = name, version, instructions
        self.tools: dict[str, Tool] = {}
        self.resources: dict[str, Resource] = {}
        self.prompts: dict[str, Prompt] = {}
        self.initialized = False          # set by notifications/initialized
        self.protocol_version: str | None = None

    # registration -------------------------------------------------------
    def tool(self, name: str, description: str, input_schema: dict):
        """Decorator: register a Python function as a tool."""
        def wrap(func):
            self.tools[name] = Tool(name, description, input_schema, func)
            return func
        return wrap

    def add_resource(self, resource: Resource) -> None:
        self.resources[resource.uri] = resource

    def add_prompt(self, prompt: Prompt) -> None:
        self.prompts[prompt.name] = prompt

    # dispatch -----------------------------------------------------------
    def handle(self, msg: Any) -> dict | None:
        """Process one decoded message. Returns a response, or None for notifications."""
        if not isinstance(msg, dict) or msg.get("jsonrpc") != JSONRPC \
                or not isinstance(msg.get("method"), str):
            rid = msg.get("id") if isinstance(msg, dict) else None
            return make_error(rid, INVALID_REQUEST, "not a JSON-RPC 2.0 request")
        is_notification = "id" not in msg
        method, params = msg["method"], msg.get("params", {}) or {}
        if is_notification:
            if method == "notifications/initialized":
                self.initialized = True
            return None                    # never answer a notification
        rid = msg["id"]
        handler = {
            "initialize": self._initialize,
            "ping": lambda p: {},
            "tools/list": self._tools_list,
            "tools/call": self._tools_call,
            "resources/list": self._resources_list,
            "resources/read": self._resources_read,
            "prompts/list": self._prompts_list,
            "prompts/get": self._prompts_get,
        }.get(method)
        if handler is None:
            return make_error(rid, METHOD_NOT_FOUND, f"method not found: {method}")
        try:
            return make_result(rid, handler(params))
        except _ParamsError as e:
            return make_error(rid, INVALID_PARAMS, str(e))
        except Exception as e:  # noqa: BLE001  a bug in the server, not the caller
            return make_error(rid, INTERNAL_ERROR, f"internal error: {e}")

    def _initialize(self, params: dict) -> dict:
        requested = params.get("protocolVersion")
        # Version negotiation: echo the client's version if we support it,
        # otherwise answer with our latest and let the client decide.
        self.protocol_version = requested if requested in SUPPORTED_VERSIONS \
            else SUPPORTED_VERSIONS[0]
        result = {
            "protocolVersion": self.protocol_version,
            "capabilities": {
                "tools": {"listChanged": False},
                "resources": {"listChanged": False, "subscribe": False},
                "prompts": {"listChanged": False},
            },
            "serverInfo": {"name": self.name, "version": self.version},
        }
        if self.instructions:
            result["instructions"] = self.instructions
        return result

    def _tools_list(self, params: dict) -> dict:
        return {"tools": [
            {"name": t.name, "description": t.description, "inputSchema": t.input_schema}
            for t in self.tools.values()
        ]}

    def _tools_call(self, params: dict) -> dict:
        name = params.get("name")
        if name not in self.tools:
            raise _ParamsError(f"unknown tool: {name}")
        tool, args = self.tools[name], params.get("arguments", {})
        problems = validate_arguments(tool.input_schema, args)
        if problems:
            # A tool execution error: a normal result the model can read and fix.
            return {"content": [{"type": "text", "text": "; ".join(problems)}], "isError": True}
        try:
            value = tool.func(**args)
        except Exception as e:  # noqa: BLE001  the tool failed; report, don't crash
            return {"content": [{"type": "text", "text": f"{type(e).__name__}: {e}"}],
                    "isError": True}
        text = value if isinstance(value, str) else json.dumps(value)
        return {"content": [{"type": "text", "text": text}], "isError": False}

    def _resources_list(self, params: dict) -> dict:
        return {"resources": [
            {"uri": r.uri, "name": r.name, "description": r.description, "mimeType": r.mime_type}
            for r in self.resources.values()
        ]}

    def _resources_read(self, params: dict) -> dict:
        uri = params.get("uri")
        if uri not in self.resources:
            raise _ParamsError(f"unknown resource: {uri}")
        r = self.resources[uri]
        return {"contents": [{"uri": r.uri, "mimeType": r.mime_type, "text": r.text}]}

    def _prompts_list(self, params: dict) -> dict:
        return {"prompts": [
            {"name": p.name, "description": p.description, "arguments": p.arguments}
            for p in self.prompts.values()
        ]}

    def _prompts_get(self, params: dict) -> dict:
        name = params.get("name")
        if name not in self.prompts:
            raise _ParamsError(f"unknown prompt: {name}")
        p, args = self.prompts[name], params.get("arguments", {}) or {}
        missing = [a["name"] for a in p.arguments if a.get("required") and a["name"] not in args]
        if missing:
            raise _ParamsError(f"missing prompt arguments: {missing}")
        text = p.template.format(**args)
        return {"description": p.description,
                "messages": [{"role": "user", "content": {"type": "text", "text": text}}]}


class _ParamsError(Exception):
    """Raised by handlers when the request's params are wrong (-32602)."""


def handle_line(server: MCPServer, line: str) -> str | None:
    """Decode one line, dispatch it, encode the reply (or None)."""
    try:
        msg = json.loads(line)
    except json.JSONDecodeError as e:
        return encode(make_error(None, PARSE_ERROR, f"parse error: {e.msg}"))
    reply = server.handle(msg)
    return None if reply is None else encode(reply)


def serve_stdio(server: MCPServer, stdin: IO[str] | None = None,
                stdout: IO[str] | None = None) -> None:
    """Read requests line by line until EOF. stdout carries only protocol
    messages; anything else (logs) must go to stderr."""
    stdin = stdin or sys.stdin
    stdout = stdout or sys.stdout
    for line in stdin:
        if not line.strip():
            continue
        out = handle_line(server, line)
        if out is not None:
            stdout.write(out)
            stdout.flush()


# ------------------------------------------------------------------ client

class MCPError(Exception):
    """A JSON-RPC error object returned by the server."""

    def __init__(self, code: int, message: str):
        super().__init__(f"[{code}] {message}")
        self.code = code


class MCPClient:
    """Launches a server as a subprocess and talks to it over its stdin/stdout."""

    def __init__(self, command: list[str]):
        self.proc = subprocess.Popen(
            command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, bufsize=1)
        self._next_id = 1
        self.server_info: dict = {}

    def send_raw(self, line: str) -> None:
        self.proc.stdin.write(line)
        self.proc.stdin.flush()

    def request(self, method: str, params: dict | None = None) -> dict:
        rid = self._next_id
        self._next_id += 1
        self.send_raw(encode(make_request(rid, method, params)))
        while True:                      # skip anything that is not our answer
            line = self.proc.stdout.readline()
            if not line:
                raise ConnectionError("server closed the connection")
            reply = json.loads(line)
            if reply.get("id") == rid:
                break
        if "error" in reply:
            raise MCPError(reply["error"]["code"], reply["error"]["message"])
        return reply["result"]

    def notify(self, method: str, params: dict | None = None) -> None:
        self.send_raw(encode(make_notification(method, params)))

    def initialize(self, protocol_version: str = SUPPORTED_VERSIONS[0]) -> dict:
        result = self.request("initialize", {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": {"name": "brainzap-client", "version": "0.1.0"},
        })
        if result["protocolVersion"] not in SUPPORTED_VERSIONS:
            self.close()
            raise MCPError(INVALID_REQUEST, "no common protocol version")
        self.server_info = result
        self.notify("notifications/initialized")
        return result

    def list_tools(self) -> list[dict]:
        return self.request("tools/list")["tools"]

    def call_tool(self, name: str, arguments: dict) -> dict:
        return self.request("tools/call", {"name": name, "arguments": arguments})

    def list_resources(self) -> list[dict]:
        return self.request("resources/list")["resources"]

    def read_resource(self, uri: str) -> str:
        return self.request("resources/read", {"uri": uri})["contents"][0]["text"]

    def get_prompt(self, name: str, arguments: dict) -> list[dict]:
        return self.request("prompts/get", {"name": name, "arguments": arguments})["messages"]

    def close(self) -> None:
        """Close stdin (the server sees EOF and exits), then wait."""
        if self.proc.poll() is None:
            self.proc.stdin.close()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()
        for f in (self.proc.stdout, self.proc.stderr):
            if f and not f.closed:
                f.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


# -------------------------------------------------------- host + fake LLM

def mcp_tool_to_llm_schema(tool: dict) -> dict:
    """Translate an MCP tool listing into the {name, description, parameters}
    shape used by the tool-use chapter."""
    return {"name": tool["name"], "description": tool["description"],
            "parameters": tool["inputSchema"]}


def fake_tool_llm(messages: list[dict], tools: list[dict]) -> str:
    """A deterministic stand-in for an LLM, NOT a real model.

    Rules: if the last message is a tool result, answer with it. If the user
    asks to add two numbers and an `add` tool is offered, emit a JSON tool
    call. If the user asks to count words and `word_count` is offered, do so.
    Otherwise reply that no tool fits.
    """
    last = messages[-1]
    names = {t["name"] for t in tools}
    if last["role"] == "tool":
        return f"The answer is {last['content']}."
    text = last["content"]
    m = re.search(r"add (-?\d+(?:\.\d+)?) and (-?\d+(?:\.\d+)?)", text, re.I)
    if m and "add" in names:
        a, b = (json.loads(g) for g in m.groups())
        return json.dumps({"tool": "add", "arguments": {"a": a, "b": b}})
    m = re.search(r"count the words in '([^']*)'", text, re.I)
    if m and "word_count" in names:
        return json.dumps({"tool": "word_count", "arguments": {"text": m.group(1)}})
    return "I have no tool for that."


def run_host_turn(client: MCPClient, user_text: str,
                  llm: Callable[[list[dict], list[dict]], str] = fake_tool_llm) -> tuple[str, list[dict]]:
    """One host turn: offer the server's tools to the model, run at most one
    tool call through the MCP client, and return (final answer, transcript)."""
    tools = [mcp_tool_to_llm_schema(t) for t in client.list_tools()]
    messages = [{"role": "user", "content": user_text}]
    reply = llm(messages, tools)
    messages.append({"role": "assistant", "content": reply})
    try:
        call = json.loads(reply)
    except json.JSONDecodeError:
        return reply, messages
    if not isinstance(call, dict) or "tool" not in call:
        return reply, messages
    result = client.call_tool(call["tool"], call.get("arguments", {}))
    text = "".join(c["text"] for c in result["content"] if c["type"] == "text")
    messages.append({"role": "tool", "content": text, "isError": result["isError"]})
    final = llm(messages, tools)
    messages.append({"role": "assistant", "content": final})
    return final, messages
