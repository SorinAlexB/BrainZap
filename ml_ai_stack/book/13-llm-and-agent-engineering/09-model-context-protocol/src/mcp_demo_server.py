"""A small demo MCP server. Run it as a subprocess; it speaks JSON-RPC on stdio.

    python src/mcp_demo_server.py

It exposes two tools (add, word_count), one resource and one prompt.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from mcp_jsonrpc import MCPServer, Prompt, Resource, serve_stdio  # noqa: E402


def build_server() -> MCPServer:
    server = MCPServer("demo-notes", version="1.0.0",
                       instructions="Arithmetic and word counting for notes.")

    @server.tool("add", "Add two numbers and return the sum.", {
        "type": "object",
        "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
        "required": ["a", "b"],
        "additionalProperties": False,
    })
    def add(a, b):
        return str(a + b)

    @server.tool("word_count", "Count whitespace-separated words in a text.", {
        "type": "object",
        "properties": {"text": {"type": "string"}},
        "required": ["text"],
        "additionalProperties": False,
    })
    def word_count(text):
        return str(len(text.split()))

    server.add_resource(Resource(
        uri="notes://welcome", name="welcome",
        description="The team's welcome note.",
        text="Welcome. Stand-up is at 09:30. Deploys freeze on Fridays."))

    server.add_prompt(Prompt(
        name="summarize", description="Summarize a note in a given number of words.",
        template="Summarize the following note in at most {words} words:\n\n{note}",
        arguments=[{"name": "note", "description": "The note text", "required": True},
                   {"name": "words", "description": "Word limit", "required": True}]))
    return server


if __name__ == "__main__":
    print("demo-notes server starting", file=sys.stderr)   # logs go to stderr only
    serve_stdio(build_server())
