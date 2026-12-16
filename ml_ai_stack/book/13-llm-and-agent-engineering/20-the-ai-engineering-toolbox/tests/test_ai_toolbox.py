"""Tests for chapter 13.20: message formats, cost, routing, the vector-store interface and the solutions."""
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from ai_toolbox import (FakeProvider, InMemoryVectorStore, ProviderError, Router, cosine,  # noqa: E402
                        cost_usd, estimate_tokens, retrieve_then_answer, to_chat_completions_format,
                        to_system_field_format)
from ai_toolbox_solutions import (CircuitBreaker, TenantStore, cost_per_success,  # noqa: E402
                                  from_system_field_format)

CONV = [{"role": "system", "content": "S"}, {"role": "user", "content": "a"},
        {"role": "assistant", "content": "b"}, {"role": "user", "content": "c"}, {"role": "user", "content": "d"}]


def provider(name, price, quality, window=10_000, fails=()):
    return FakeProvider(name, price, price * 4, quality, window, 100, set(fails))


def test_formats_keep_content_and_merge_turns():
    chat = to_chat_completions_format(CONV)["messages"]
    assert chat == CONV and chat is not CONV
    sf = to_system_field_format(CONV)
    assert sf["system"] == "S"
    assert [m["role"] for m in sf["messages"]] == ["user", "assistant", "user"]
    assert sf["messages"][-1]["content"] == "c\n\nd"
    with pytest.raises(ValueError):
        to_system_field_format([{"role": "assistant", "content": "hi"}])
    with pytest.raises(ValueError):
        to_chat_completions_format([{"role": "tool", "content": "x"}])


def test_cost_and_token_estimate():
    assert cost_usd(1_000_000, 0, 3.0, 15.0) == pytest.approx(3.0)
    assert cost_usd(2_000, 300, 3.0, 15.0) == pytest.approx(0.0105)
    assert estimate_tokens("") == 0 and estimate_tokens("abcd" * 10) == 10 and estimate_tokens("a") == 1


def test_router_orders_filters_and_falls_back():
    cheap, mid, top = provider("cheap", 0.1, 0.8, window=100, fails={1}), provider("mid", 1, 0.9), provider("top", 5, 0.95)
    r = Router([top, mid, cheap], min_quality=0.75)
    assert [p.name for p in r.candidates(50)] == ["cheap", "mid", "top"]
    assert [p.name for p in r.candidates(500)] == ["mid", "top"]
    out = r.complete([{"role": "user", "content": "hello"}])
    assert out["provider"] == "mid" and r.trace[0][0] == "cheap" and r.trace[1] == ("mid", "ok")
    assert out["cost_usd"] == pytest.approx(cost_usd(out["tokens_in"], out["tokens_out"], 1, 4))


def test_router_raises_when_nothing_qualifies_or_all_fail():
    with pytest.raises(ProviderError):
        Router([provider("a", 1, 0.5)], min_quality=0.9).complete([{"role": "user", "content": "x"}])
    with pytest.raises(ProviderError):
        Router([provider("a", 1, 0.9, fails={1}), provider("b", 2, 0.9, fails={1})]).complete(
            [{"role": "user", "content": "x"}])


def test_vector_store_search_filter_and_rag_wiring():
    s = InMemoryVectorStore(dim=2)
    s.upsert("x", [1, 0], {"t": 1})
    s.upsert("y", [0, 1], {"t": 2})
    s.upsert("z", [1, 1], {"t": 1})
    assert [d for d, _ in s.query([1, 0.1], 2)] == ["x", "z"]
    assert [d for d, _ in s.query([0, 1], 3, where={"t": 1})] == ["z", "x"]
    assert cosine([0, 0], [1, 1]) == 0.0
    with pytest.raises(ValueError):
        s.upsert("bad", [1, 2, 3], {})
    seen = {}

    def llm(messages):
        seen["m"] = messages
        return {"text": "ok"}
    out = retrieve_then_answer(s, lambda q: [1, 0], llm, "q", k=1)
    assert out == {"answer": "ok", "sources": ["x"]} and "x" in seen["m"][0]["content"]


def test_cost_per_success():
    assert cost_per_success(0.002, 0.6) == pytest.approx(0.0033333, rel=1e-4)
    assert cost_per_success(0.003, 0.95) == pytest.approx(0.0031579, rel=1e-4)
    with pytest.raises(ValueError):
        cost_per_success(1, 0)


def test_circuit_breaker_opens_and_half_opens():
    cb = CircuitBreaker(provider("p", 1, 0.9, fails={1, 2, 3}), threshold=3, cooldown=5)
    msg = [{"role": "user", "content": "x"}]
    for _ in range(3):
        with pytest.raises(ProviderError):
            cb.complete(msg)
    for _ in range(5):
        with pytest.raises(ProviderError, match="circuit open"):
            cb.complete(msg)
    assert cb.provider.calls == 3 and cb.skipped == 5
    assert cb.complete(msg)["text"].startswith("[p]")


def test_round_trip_is_lossy_only_where_turns_merged():
    back = from_system_field_format(to_system_field_format(CONV))
    assert back[:3] == CONV[:3] and back[3]["content"] == "c\n\nd" and len(back) == 4
    assert from_system_field_format({"messages": [{"role": "user", "content": "u"}]}) == [{"role": "user", "content": "u"}]


def test_tenant_store_isolates_tenants():
    ts = TenantStore(InMemoryVectorStore(dim=2))
    ts.upsert("acme", "doc", [1, 0], {})
    ts.upsert("globex", "doc", [1, 0], {})
    assert ts.query("acme", [1, 0], 5) == [("doc", pytest.approx(1.0))]
    assert len(ts.inner.rows) == 2
    with pytest.raises(PermissionError):
        ts.query("acme", [1, 0], 5, where={"tenant": "globex"})
    assert ts.log == ["blocked cross-tenant query by acme"]
    with pytest.raises(ValueError):
        ts.query("", [1, 0], 5)
