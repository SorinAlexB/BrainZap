"""Tests for chapter 13.22: SSE encoding and parsing, cancellation, rate limits and the solutions."""
import json
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from ai_streaming import SSEParser, TokenBucket, fake_llm_tokens, sse_encode, stream_answer  # noqa: E402
from ai_streaming_solutions import DailyBudget, coalesce, keepalive, resume_events  # noqa: E402


def test_encode_multiline_and_fields():
    assert sse_encode("a\nb") == "data: a\ndata: b\n\n"
    assert sse_encode("x", event="e", event_id="1") == "id: 1\nevent: e\ndata: x\n\n"


def test_parser_round_trips_for_every_chunk_size():
    wire = sse_encode("one\ntwo", event="token", event_id="1") + sse_encode("three")
    for size in range(1, len(wire) + 1):
        p = SSEParser()
        evs = [e for i in range(0, len(wire), size) for e in p.feed(wire[i:i + size])]
        assert evs == [{"event": "token", "data": "one\ntwo", "id": "1"}, {"event": "message", "data": "three"}]
        assert p.last_event_id == "1" and p.buffer == ""


def test_parser_handles_crlf_comments_and_no_space():
    p = SSEParser()
    assert p.feed(": ping\r\n\r\ndata:x\r\n\r\n") == [{"event": "message", "data": "x"}]


def test_stream_answer_full_and_cancelled():
    full = stream_answer(fake_llm_tokens("a b c"), lambda: False)
    assert full.tokens_generated == 3 and not full.cancelled and "event: done" in full.events[-1]
    text = "".join(json.loads(e["data"])["delta"] for e in SSEParser().feed("".join(full.events)) if e["event"] == "token")
    assert text == "a b c"
    cut = stream_answer(fake_llm_tokens("a b c d"), lambda: True)
    assert cut.cancelled and cut.tokens_generated == 0 and cut.events == []


def test_token_bucket_burst_refill_and_isolation():
    tb = TokenBucket(capacity=2, rate=1.0)
    assert [tb.allow("u", 0.0) for _ in range(3)] == [True, True, False]
    assert tb.allow("u", 0.5) is False and tb.allow("u", 1.0) is True
    assert tb.allow("v", 0.0) is True
    assert TokenBucket(capacity=10, rate=1).allow("w", 0.0, cost=11) is False
    tb2 = TokenBucket(capacity=3, rate=1)
    tb2.allow("u", 0.0)
    assert tb2.allow("u", 100.0, cost=3) is True          # refill is capped at capacity


def test_keepalive_is_ignored():
    p = SSEParser()
    assert p.feed(keepalive() + sse_encode("x")) == [{"event": "message", "data": "x"}]


def test_resume_events():
    toks = ["a", "b", "c", "d"]
    evs = SSEParser().feed("".join(resume_events(toks, "1")))
    assert [e.get("id") for e in evs] == ["2", "3", None] and evs[-1]["event"] == "done"
    assert len(resume_events(toks, None)) == 5 and len(resume_events(toks, "3")) == 1
    with pytest.raises(ValueError):
        resume_events(toks, "9")


def test_daily_budget():
    b = DailyBudget(10_000)
    b.record("u", "2026-12-15", 9_500)
    assert not b.can_spend("u", "2026-12-15", 800)
    assert b.can_spend("u", "2026-12-15", 500) and b.can_spend("u", "2026-12-16", 800)


def test_coalesce():
    arr = [(0, "a"), (10, "b"), (20, "c"), (60, "d"), (70, "e"), (130, "f")]
    assert coalesce(arr, 50) == ["abc", "de", "f"]
    assert coalesce([], 50) == []
