import io
import json
import subprocess
import sys
from pathlib import Path

import pytest

from mcp_jsonrpc import (INTERNAL_ERROR, INVALID_PARAMS, INVALID_REQUEST, METHOD_NOT_FOUND,
                         PARSE_ERROR, SUPPORTED_VERSIONS, MCPClient, MCPError, MCPServer,
                         encode, fake_tool_llm, handle_line, make_notification, make_request,
                         run_host_turn, serve_stdio, validate_arguments)
from mcp_demo_server import build_server
from mcp_solutions import classify_message, handle_batch, paginate, register_temperature_tool

SERVER = str(Path(__file__).resolve().parent.parent / "src" / "mcp_demo_server.py")


def test_encode_is_one_line_even_with_newlines_in_strings():
    line = encode(make_request(1, "tools/call", {"name": "x", "arguments": {"t": "a\nb"}}))
    assert line.endswith("\n") and line.count("\n") == 1
    assert json.loads(line)["params"]["arguments"]["t"] == "a\nb"


def test_notification_has_no_id_and_gets_no_reply():
    s = build_server()
    n = make_notification("notifications/initialized")
    assert "id" not in n
    assert s.handle(n) is None and s.initialized


@pytest.mark.parametrize("asked,expected", [
    ("2025-06-18", "2025-06-18"), ("2024-11-05", "2024-11-05"), ("1999-01-01", SUPPORTED_VERSIONS[0])])
def test_version_negotiation(asked, expected):
    r = build_server().handle(make_request(1, "initialize", {"protocolVersion": asked}))
    assert r["result"]["protocolVersion"] == expected
    assert r["id"] == 1 and "tools" in r["result"]["capabilities"]


def test_error_codes():
    s = build_server()
    assert s.handle(make_request(1, "nope"))["error"]["code"] == METHOD_NOT_FOUND
    assert s.handle(make_request(2, "tools/call", {"name": "nope"}))["error"]["code"] == INVALID_PARAMS
    assert s.handle({"id": 3, "method": "ping"})["error"]["code"] == INVALID_REQUEST  # no jsonrpc
    assert json.loads(handle_line(s, "{bad json"))["error"]["code"] == PARSE_ERROR
    assert json.loads(handle_line(s, "{bad json"))["id"] is None


def test_internal_error_when_handler_breaks():
    s = MCPServer("x")
    s.prompts["p"] = None  # corrupt state: prompts/list will crash
    assert s.handle(make_request(1, "prompts/list"))["error"]["code"] == INTERNAL_ERROR


def test_tool_errors_are_results_not_protocol_errors():
    s = build_server()
    bad = s.handle(make_request(1, "tools/call", {"name": "add", "arguments": {"a": 1}}))
    assert bad["result"]["isError"] is True and "missing required argument 'b'" in bad["result"]["content"][0]["text"]
    extra = s.handle(make_request(2, "tools/call", {"name": "add", "arguments": {"a": 1, "b": 2, "c": 3}}))
    assert extra["result"]["isError"] is True


def test_validate_arguments_rejects_bool_as_number():
    schema = {"type": "object", "properties": {"n": {"type": "number"}}, "required": ["n"]}
    assert validate_arguments(schema, {"n": 3}) == []
    assert validate_arguments(schema, {"n": 2.5}) == []
    assert validate_arguments(schema, {"n": True}) != []
    assert validate_arguments(schema, [1]) == ["arguments must be an object"]


def test_serve_stdio_with_string_streams():
    inp = io.StringIO(encode(make_request(1, "ping")) + "\n" + encode(make_notification("x"))
                      + encode(make_request(2, "tools/list")))
    out = io.StringIO()
    serve_stdio(build_server(), inp, out)
    replies = [json.loads(l) for l in out.getvalue().splitlines()]
    assert [r["id"] for r in replies] == [1, 2]
    assert replies[0]["result"] == {}
    assert {t["name"] for t in replies[1]["result"]["tools"]} == {"add", "word_count"}


def test_client_over_real_pipes():
    with MCPClient([sys.executable, SERVER]) as c:
        info = c.initialize()
        assert info["serverInfo"]["name"] == "demo-notes"
        assert c.call_tool("add", {"a": 2, "b": 3})["content"][0]["text"] == "5"
        assert c.call_tool("word_count", {"text": "one two  three"})["content"][0]["text"] == "3"
        assert "Fridays" in c.read_resource("notes://welcome")
        assert [r["uri"] for r in c.list_resources()] == ["notes://welcome"]
        msgs = c.get_prompt("summarize", {"note": "N", "words": 3})
        assert msgs[0]["role"] == "user" and msgs[0]["content"]["text"].endswith("N")
        with pytest.raises(MCPError) as e:
            c.get_prompt("summarize", {"note": "N"})
        assert e.value.code == INVALID_PARAMS
    assert c.proc.returncode == 0


def test_host_turn_with_fake_llm():
    with MCPClient([sys.executable, SERVER]) as c:
        c.initialize()
        answer, transcript = run_host_turn(c, "add -3 and 10 please")
        assert answer == "The answer is 7." and transcript[2]["role"] == "tool"
        answer, transcript = run_host_turn(c, "hello")
        assert answer == "I have no tool for that." and len(transcript) == 2


def test_fake_llm_is_deterministic_and_respects_tool_list():
    msgs = [{"role": "user", "content": "add 1 and 2"}]
    assert fake_tool_llm(msgs, [{"name": "add"}]) == fake_tool_llm(msgs, [{"name": "add"}])
    assert fake_tool_llm(msgs, []) == "I have no tool for that."


def test_raw_wire_session():
    wire = encode(make_request(1, "initialize", {"protocolVersion": "2025-03-26"})) + \
        encode(make_notification("notifications/initialized")) + encode(make_request(2, "ping"))
    out = subprocess.run([sys.executable, SERVER], input=wire, capture_output=True,
                         text=True, timeout=10)
    replies = [json.loads(l) for l in out.stdout.splitlines()]
    assert [r["id"] for r in replies] == [1, 2]
    assert "starting" in out.stderr  # logs on stderr, never stdout


# ---------------------------------------------------------- solutions

def test_classify_message():
    assert classify_message(make_request(1, "ping")) == "request"
    assert classify_message(make_notification("x")) == "notification"
    assert classify_message({"jsonrpc": "2.0", "id": 1, "result": {}}) == "result"
    assert classify_message({"jsonrpc": "2.0", "id": 1, "error": {"code": 1, "message": ""}}) == "error"
    assert classify_message({"jsonrpc": "2.0", "id": 1, "result": {}, "error": {}}) == "invalid"
    assert classify_message({"jsonrpc": "1.0", "id": 1, "method": "x"}) == "invalid"


@pytest.mark.parametrize("n,size", [(0, 3), (1, 3), (7, 3), (9, 3), (10, 1)])
def test_paginate_walks_everything_once(n, size):
    items, seen, cursor = list(range(n)), [], None
    while True:
        page, cursor = paginate(items, cursor, size)
        seen += page
        if cursor is None:
            break
    assert seen == items


def test_temperature_tool():
    s = build_server()
    register_temperature_tool(s)
    ok = s.handle(make_request(1, "tools/call", {"name": "celsius_to_fahrenheit", "arguments": {"celsius": 100}}))
    assert ok["result"]["content"][0]["text"] == "212"
    bad = s.handle(make_request(2, "tools/call", {"name": "celsius_to_fahrenheit", "arguments": {"celsius": "hot"}}))
    assert bad["result"]["isError"] is True


def test_handle_batch_rules():
    s = build_server()
    assert json.loads(handle_batch(s, "[]"))["error"]["code"] == INVALID_REQUEST
    assert handle_batch(s, json.dumps([make_notification("a"), make_notification("b")])) is None
    out = json.loads(handle_batch(s, json.dumps([make_request(1, "ping"), make_notification("a"), 5])))
    assert len(out) == 2 and out[0]["id"] == 1 and out[1]["error"]["code"] == INVALID_REQUEST
    assert json.loads(handle_batch(s, json.dumps(make_request(9, "ping"))))["id"] == 9
