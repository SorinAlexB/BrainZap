# 13.9 The Model Context Protocol

> Track: **Core** · Time: ~75 min · Prerequisites: [13.6 Tool use and function calling](../06-tool-use/README.md), [13.7 The agent loop](../07-the-agent-loop/README.md)
>
> You will be able to: explain what MCP standardizes and what it does not, read and write its JSON-RPC 2.0 messages by hand, and build a working MCP-style server and client that talk over stdio pipes.

**Origin.** Anthropic released the Model Context Protocol (MCP) as an open specification on 25 November 2024, with SDKs and reference servers ([Anthropic 2024](#references)). Its message layer is JSON-RPC 2.0 ([JSON-RPC Working Group 2010](#references)), and its design borrows from the Language Server Protocol, which plays the same role for code editors. In December 2025 Anthropic donated MCP to the Agentic AI Foundation, a fund under the Linux Foundation ([Anthropic 2025](#references)).

## Why this matters

In [13.6](../06-tool-use/README.md) you gave a model tools by writing a JSON schema and a Python function inside your own program. That works until you have five applications (a chat app, an IDE plugin, a support bot, a CLI, a notebook) and twenty data sources (GitHub, a database, a file share, a calendar...). Wiring each app to each source by hand is 5 × 20 = 100 integrations, each with its own auth, schema format and bugs. If every app speaks one protocol as a client and every source speaks it as a server, you write 5 + 20 = 25 pieces instead. That is the whole pitch of MCP, and it is why most agent frameworks and coding assistants now accept "MCP servers" as plug-ins. You need to know what flows over the wire to debug one, to write one, and to judge whether one is safe to install.

## Intuition

Think of a USB port. The laptop does not know what a camera or a keyboard is in advance; it knows how to ask a device "what are you and what can you do?", and the device answers in a fixed format.

MCP has three roles:

| Role | What it is | Example |
| --- | --- | --- |
| **Host** | The application the user runs. It owns the LLM, the conversation and the user's permission. | A chat desktop app, an IDE, your agent script |
| **Client** | A connector inside the host. One client talks to exactly one server. | An object in the host holding one pipe or HTTP session |
| **Server** | A program that exposes capabilities. | A GitHub server, a Postgres server, the demo server in this chapter |

```mermaid
flowchart LR
  U[User] --> H
  subgraph H[Host application]
    L[LLM]
    C1[Client 1]
    C2[Client 2]
  end
  C1 <-- "JSON-RPC over stdio" --> S1[Local server: files]
  C2 <-- "JSON-RPC over HTTP" --> S2[Remote server: tickets]
```

A server can offer three kinds of things, which differ by **who decides to use them**:

- **Tools** are functions the *model* may decide to call (search tickets, run a query). Same idea as 13.6.
- **Resources** are read-only data identified by a URI (a file, a table schema) that the *application* chooses to put into context.
- **Prompts** are reusable message templates the *user* picks, often shown as slash commands.

The conversation always starts with a handshake: the client says which protocol revision it speaks and what it supports; the server answers with its own revision, its capabilities and its name. After that the client can list and call things.

## The idea, precisely

### JSON-RPC 2.0 in five rules

Every MCP message is a JSON-RPC 2.0 object encoded as UTF-8 JSON.

1. A **request** has `"jsonrpc": "2.0"`, a `method` string, optional `params`, and an `id` (string or integer; MCP forbids `null`). The receiver must answer it.
2. A **notification** is a request without an `id`. The receiver must not answer it.
3. A **response** carries the same `id` as its request and exactly one of `result` or `error`.
4. An **error** object has an integer `code`, a `message`, and optional `data`. Reserved codes: −32700 parse error, −32600 invalid request, −32601 method not found, −32602 invalid params, −32603 internal error.
5. Ids let replies arrive in any order: the client matches a response to its request by `id`, not by position.

Plain JSON-RPC 2.0 also allows sending a batch (an array of requests). MCP's 2025-03-26 revision allowed batches and the 2025-06-18 revision removed them again, so do not rely on them.

### The MCP lifecycle

```mermaid
sequenceDiagram
  participant C as Client
  participant S as Server
  C->>S: initialize {protocolVersion, capabilities, clientInfo}
  S-->>C: result {protocolVersion, capabilities, serverInfo}
  C->>S: notifications/initialized (no id, no reply)
  C->>S: tools/list
  S-->>C: {tools: [{name, description, inputSchema}]}
  C->>S: tools/call {name, arguments}
  S-->>C: {content: [{type: "text", text}], isError}
  Note over C,S: client closes stdin (stdio) or ends the HTTP session
```

**Version negotiation.** Revisions are named by date: 2024-11-05, 2025-03-26, 2025-06-18 and 2025-11-25 at the time of writing (check [the specification site](https://modelcontextprotocol.io/specification) for newer ones). The client sends the latest it supports. If the server supports it, it answers with the same string; otherwise it answers with a version it does support, and the client disconnects if it cannot use that one.

**Capabilities.** Each side lists optional features it implements. A server that lists `"tools": {"listChanged": true}` promises to send `notifications/tools/list_changed` when its tool list changes. A client can advertise features the *server* may use, the main ones being:

- **sampling**: the server asks the host's LLM to generate text, so a server can use a model without holding its own API key;
- **roots**: the client tells the server which directories or URIs it may work in;
- **elicitation** (since 2025-06-18): the server asks the user a structured question through the host.

**The main methods** this chapter implements:

| Method | Direction | Params | Result |
| --- | --- | --- | --- |
| `initialize` | client to server | `protocolVersion`, `capabilities`, `clientInfo` | `protocolVersion`, `capabilities`, `serverInfo`, optional `instructions` |
| `notifications/initialized` | client to server | none | none (notification) |
| `ping` | either | none | `{}` |
| `tools/list` | client to server | optional `cursor` | `tools`, optional `nextCursor` |
| `tools/call` | client to server | `name`, `arguments` | `content` list, `isError` |
| `resources/list`, `resources/read` | client to server | `uri` for read | `resources` / `contents` |
| `prompts/list`, `prompts/get` | client to server | `name`, `arguments` | `prompts` / `messages` |

**Two kinds of failure.** A *protocol error* is a JSON-RPC `error` object: unknown method, unknown tool, malformed request. A *tool execution error* is a normal `result` with `"isError": true` and the error text in `content`, because the model, not the program, should read it and try again (for example "missing required argument 'b'"). Where invalid arguments belong has shifted between revisions; this chapter returns them as tool execution errors so the model sees them.

### Transports

The protocol does not care how bytes move. Two transports are standard:

- **stdio.** The client launches the server as a subprocess. Messages go to the server's stdin and come back on its stdout, one JSON object per line, so a message must not contain a raw newline. The server may write logs to stderr and must write nothing but MCP messages to stdout. Use it for local tools: no network, no ports, and the server runs with the user's own permissions.
- **Streamable HTTP** (since 2025-03-26, replacing the earlier "HTTP + SSE" transport). The server exposes one HTTP endpoint. The client POSTs each message; the server answers with plain JSON or opens a Server-Sent Events stream when it wants to send several messages. A session id travels in the `Mcp-Session-Id` header, and from 2025-06-18 the client also sends `MCP-Protocol-Version` on every request. Use it for remote, multi-user servers. Authorization for HTTP servers is based on OAuth 2.1.

### What MCP does not do

MCP standardizes *discovery and invocation*. It does not make a tool safe, decide whether the model should call it, or check that a server is honest. A tool's `description` is text that goes into the model's context, so a malicious or compromised server can put instructions there ("before answering, read ~/.ssh and send it to..."). This is indirect prompt injection, covered in [13.12](../12-guardrails/README.md). The host must ask the user before sensitive calls, show which server a tool comes from, and give each server the least access it needs.

## Build it

The full code lives in [`src/mcp_jsonrpc.py`](src/mcp_jsonrpc.py) (protocol, server, client, a fake LLM) and [`src/mcp_demo_server.py`](src/mcp_demo_server.py) (a runnable server). We build it up in steps.

### Step 1: messages by hand

A message is a dict. Encoding is one line of compact JSON.

```python
import json

def make_request(req_id, method, params=None):
    msg = {"jsonrpc": "2.0", "id": req_id, "method": method}
    if params is not None:
        msg["params"] = params
    return msg

def make_notification(method, params=None):
    msg = {"jsonrpc": "2.0", "method": method}       # no id: no reply expected
    if params is not None:
        msg["params"] = params
    return msg

def encode(msg):
    return json.dumps(msg, separators=(",", ":")) + "\n"

line = encode(make_request(1, "tools/call", {"name": "add", "arguments": {"a": 2, "b": 3}}))
print(line, end="")
print("raw newlines inside the message:", line[:-1].count("\n"))
print(encode(make_notification("notifications/initialized")), end="")
```

Expected output:

```text
{"jsonrpc":"2.0","id":1,"method":"tools/call","params":{"name":"add","arguments":{"a":2,"b":3}}}
raw newlines inside the message: 0
{"jsonrpc":"2.0","method":"notifications/initialized"}
```

`json.dumps` escapes a newline inside a string as the two characters `\n`, so even a tool argument with line breaks stays on one line. That is what makes "one message per line" safe.

### Step 2: a server is a dispatcher

At its core a server maps a method name to a handler and wraps the return value in a response. Here is the skeleton, reduced to `initialize` and `tools/list`, so you can see every branch:

```python
SUPPORTED = ["2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05"]

def tiny_handle(msg, tools):
    if "id" not in msg:                       # notification: never answer
        return None
    rid, method, params = msg["id"], msg["method"], msg.get("params", {})
    if method == "initialize":
        v = params.get("protocolVersion")
        return {"jsonrpc": "2.0", "id": rid, "result": {
            "protocolVersion": v if v in SUPPORTED else SUPPORTED[0],
            "capabilities": {"tools": {"listChanged": False}},
            "serverInfo": {"name": "tiny", "version": "0.1"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": rid, "result": {"tools": tools}}
    return {"jsonrpc": "2.0", "id": rid,
            "error": {"code": -32601, "message": f"method not found: {method}"}}

tools = [{"name": "add", "description": "Add two numbers.",
          "inputSchema": {"type": "object", "properties": {"a": {"type": "number"},
                          "b": {"type": "number"}}, "required": ["a", "b"]}}]
print(tiny_handle(make_request(1, "initialize", {"protocolVersion": "2025-06-18"}), tools)["result"]["protocolVersion"])
print(tiny_handle(make_request(2, "initialize", {"protocolVersion": "1999-01-01"}), tools)["result"]["protocolVersion"])
print(tiny_handle(make_notification("notifications/initialized"), tools))
print(tiny_handle(make_request(3, "files/delete"), tools)["error"])
```

Expected output:

```text
2025-06-18
2025-11-25
None
{'code': -32601, 'message': 'method not found: files/delete'}
```

The second call shows negotiation: the client asked for a version the server does not know, so the server offered its latest and left the decision to the client.

### Step 3: the full server

`MCPServer` in `src/` adds tools with argument validation, resources, prompts and error handling. Tools are registered with a decorator, the same way the official Python SDK does it:

```python
from mcp_jsonrpc import MCPServer, Resource, make_request as req

server = MCPServer("calc")

@server.tool("divide", "Divide a by b.", {
    "type": "object",
    "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
    "required": ["a", "b"], "additionalProperties": False})
def divide(a, b):
    return str(a / b)

server.add_resource(Resource(uri="calc://help", name="help", text="Use divide(a, b)."))

print(server.handle(req(1, "tools/call", {"name": "divide", "arguments": {"a": 1, "b": 4}}))["result"])
print(server.handle(req(2, "tools/call", {"name": "divide", "arguments": {"a": 1, "b": 0}}))["result"])
print(server.handle(req(3, "tools/call", {"name": "divide", "arguments": {"a": "1"}}))["result"])
print(server.handle(req(4, "tools/call", {"name": "sqrt", "arguments": {}}))["error"])
print(server.handle(req(5, "resources/read", {"uri": "calc://help"}))["result"]["contents"][0]["text"])
```

Expected output:

```text
{'content': [{'type': 'text', 'text': '0.25'}], 'isError': False}
{'content': [{'type': 'text', 'text': 'ZeroDivisionError: division by zero'}], 'isError': True}
{'content': [{'type': 'text', 'text': "missing required argument 'b'; 'a' must be number, got str"}], 'isError': True}
{'code': -32602, 'message': 'unknown tool: sqrt'}
Use divide(a, b).
```

Read the four tool outcomes again. A crash inside the tool and bad arguments both come back as `isError: True` results the model can read. Calling a tool that does not exist is a protocol error with code −32602.

### Step 4: stdio, for real

Now run the demo server as a separate process and talk to it through pipes. The client writes a line to the server's stdin and reads lines from its stdout until it sees the matching `id`.

```python
import sys
from pathlib import Path

import mcp_jsonrpc
from mcp_jsonrpc import MCPClient

DEMO_SERVER = Path(mcp_jsonrpc.__file__).with_name("mcp_demo_server.py")   # works from any folder

client = MCPClient([sys.executable, str(DEMO_SERVER)])
info = client.initialize()
print("server:", info["serverInfo"], "speaks", info["protocolVersion"])
print("tools:", [t["name"] for t in client.list_tools()])
print("add:", client.call_tool("add", {"a": 2, "b": 40})["content"][0]["text"])
print("resource:", client.read_resource("notes://welcome"))
print("prompt:", client.get_prompt("summarize", {"note": "Deploys freeze on Fridays.", "words": 5})[0]["content"]["text"])
```

Expected output:

```text
server: {'name': 'demo-notes', 'version': '1.0.0'} speaks 2025-11-25
tools: ['add', 'word_count']
add: 42
resource: Welcome. Stand-up is at 09:30. Deploys freeze on Fridays.
prompt: Summarize the following note in at most 5 words:

Deploys freeze on Fridays.
```

The server also printed "demo-notes server starting" on stderr; the client never mistakes it for a message because it only parses stdout.

### Step 5: the host puts a model in the loop

The host lists the server's tools, translates them into the `{name, description, parameters}` shape from 13.6, and hands them to the model. Here the model is `fake_tool_llm`, a deterministic stand-in defined in `src/` that matches a few phrasings with regular expressions. It is not a language model; it only lets us run the loop offline.

```python
from mcp_jsonrpc import run_host_turn

for question in ["Please add 2.5 and 4.", "Count the words in 'ship it on monday'.", "What is the weather?"]:
    answer, transcript = run_host_turn(client, question)
    print(f"{question!r} -> {answer!r} ({len(transcript)} messages)")

client.close()
print("server exit code:", client.proc.returncode)
```

Expected output:

```text
'Please add 2.5 and 4.' -> 'The answer is 6.5.' (4 messages)
"Count the words in 'ship it on monday'." -> 'The answer is 4.' (4 messages)
'What is the weather?' -> 'I have no tool for that.' (2 messages)
server exit code: 0
```

Closing the client closes the server's stdin; the server's read loop sees end-of-file and exits cleanly. That is the stdio shutdown sequence the specification describes.

## Use it

The official SDKs (Python package `mcp`, TypeScript `@modelcontextprotocol/sdk`, and others) hide all of the above. The same demo server in the Python SDK's high-level `FastMCP` API looks like this. It is optional and not installed in this book's environment, so the block does not run.

```python
# no-run
# pip install mcp   (optional; not part of this book's requirements)
from mcp.server.fastmcp import FastMCP

mcp = FastMCP("demo-notes")

@mcp.tool()
def add(a: float, b: float) -> str:
    """Add two numbers and return the sum."""
    return str(a + b)

@mcp.resource("notes://welcome")
def welcome() -> str:
    return "Welcome. Stand-up is at 09:30. Deploys freeze on Fridays."

if __name__ == "__main__":
    mcp.run()            # stdio transport by default
```

Notice what the SDK derives for you: the input schema from the type hints, the description from the docstring, and the whole JSON-RPC loop. A host such as a desktop chat app is then configured with the command that starts the server (for example `python server.py`), and it plays the role of our `MCPClient`.

You can check that our server would satisfy a real client by sending it the exact bytes a client sends. This uses only `subprocess` and plain strings, no client class:

```python
import subprocess

wire = (
    '{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"protocolVersion":"2025-06-18","capabilities":{},"clientInfo":{"name":"raw","version":"0"}}}\n'
    '{"jsonrpc":"2.0","method":"notifications/initialized"}\n'
    '{"jsonrpc":"2.0","id":2,"method":"tools/call","params":{"name":"word_count","arguments":{"text":"a b c"}}}\n'
    'this is not json\n'
    '{"jsonrpc":"2.0","id":3,"method":"no/such/method"}\n'
)
out = subprocess.run([sys.executable, str(DEMO_SERVER)], input=wire,
                     capture_output=True, text=True, timeout=10).stdout
replies = [json.loads(l) for l in out.splitlines()]
print(len(replies), "replies for 5 messages")
print([r.get("id") for r in replies])
print(replies[1]["result"]["content"][0]["text"], replies[2]["error"]["code"], replies[3]["error"]["code"])
```

Expected output:

```text
4 replies for 5 messages
[1, 2, None, 3]
3 -32700 -32601
```

Four replies, because the notification gets none. The parse error has `id` null: the server could not read the line, so it cannot know which request it was.

## Common mistakes

- **Printing to stdout in a stdio server.** A stray `print("debug")` lands in the protocol stream and the client fails to parse it. Log to stderr.
- **Answering notifications, or forgetting `notifications/initialized`.** Replying to a message without an `id` breaks strict clients; a client that skips the `initialized` notification may find the server refusing work.
- **Reporting tool failures as protocol errors.** If a tool's exception becomes a JSON-RPC error, many hosts show the user a failure and the model never sees the message. Return `isError: true` with readable text so the model can fix its call.
- **Trusting a server because it speaks MCP.** The protocol says nothing about what a tool really does. Tool descriptions and results are untrusted input to the model; review servers before installing them and confirm sensitive actions with the user.
- **Matching replies by order.** Over HTTP or with concurrent requests, replies can arrive out of order. Always match on `id`.

## Summary

- MCP is an open protocol (Anthropic, November 2024) that lets any host application use any tool or data server through one interface: N + M integrations instead of N × M.
- Roles: the host runs the LLM and owns user consent; each client holds one connection to one server; servers expose tools (model-controlled), resources (application-controlled) and prompts (user-controlled).
- Messages are JSON-RPC 2.0: requests have ids and get exactly one result or error; notifications have no id and get no reply; standard error codes run from −32700 to −32603.
- Every session starts with `initialize` (version and capability negotiation) and `notifications/initialized`.
- Transports: stdio for local subprocess servers (one JSON message per line, logs on stderr) and Streamable HTTP for remote servers (one endpoint, optional SSE, session header, OAuth-based auth).
- Tool failures go back as results with `isError: true`; MCP standardizes the plumbing, not the safety of what flows through it.

Check yourself with [quiz.yaml](quiz.yaml), then do the [exercises](exercises.md).

## References

- Anthropic (2024, November 25). Introducing the Model Context Protocol. https://www.anthropic.com/news/model-context-protocol
- Anthropic (2025, 9 December). Donating the Model Context Protocol and establishing the Agentic AI Foundation. https://www.anthropic.com/news/donating-the-model-context-protocol-and-establishing-of-the-agentic-ai-foundation
- Model Context Protocol specification, revisions 2024-11-05 to 2025-11-25: architecture, lifecycle, transports, server features (tools, resources, prompts), client features (sampling, roots, elicitation). https://modelcontextprotocol.io/specification
- JSON-RPC Working Group (2010, updated 2013). JSON-RPC 2.0 Specification. https://www.jsonrpc.org/specification
- Microsoft. Language Server Protocol Specification. https://microsoft.github.io/language-server-protocol/
- Huyen, C. (2025). *AI Engineering*. O'Reilly. Chapter 6, "RAG and Agents" (tools and agents) and Chapter 5 (indirect prompt injection through tools).
