"""Tests for chapter 14.15: prompt registry, release gate, sampling, cache and the solutions."""
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from llmops import (PromptRegistry, ResponseCache, paired_gate, render,  # noqa: E402
                    should_sample, sign_test_p)
from llmops_solutions import (allocate_sampling, category_gate, changed_fields,  # noqa: E402
                              promote_if_passes)


def test_registry_versions_aliases_and_rollback():
    reg = PromptRegistry()
    v1 = reg.register("p", "Hi {name}", "m", {"temperature": 0})
    v2 = reg.register("p", "Hello {name}", "m", {"temperature": 0})
    assert reg.register("p", "Hi {name}", "m", {"temperature": 0}) is v1
    assert reg.register("p", "Hi {name}", "m", {"temperature": 0.5}).number == 3   # params are part of the version
    reg.set_alias("p", "production", 1)
    reg.set_alias("p", "production", 2)
    assert reg.get("p", "production") is v2
    assert reg.rollback("p", "production") is v1
    with pytest.raises(ValueError):
        reg.rollback("p", "production")
    with pytest.raises(KeyError):
        reg.set_alias("p", "production", 9)


def test_render_requires_every_value():
    assert render("Q: {q}", q="x") == "Q: x"
    with pytest.raises(KeyError):
        render("Q: {q} {ctx}", q="x")


def test_sign_test_and_gate():
    assert sign_test_p(0, 0) == 1.0
    assert sign_test_p(5, 5) == pytest.approx(0.623, abs=1e-3)
    assert sign_test_p(30, 50) < 0.05
    base = [0.8] * 40
    g = paired_gate(base, [0.75] * 40)
    assert g["losses"] == 40 and not g["pass"]
    g = paired_gate(base, [0.8] * 40)
    assert g["ties"] == 40 and g["pass"]
    with pytest.raises(ValueError):
        paired_gate([1.0], [1.0, 0.5])


def test_sampling_is_deterministic_and_close_to_rate():
    n = sum(should_sample(f"t{i}", 0.05) for i in range(20_000))
    assert 900 < n < 1100
    assert all(should_sample(f"t{i}", 0.05) == should_sample(f"t{i}", 0.05) for i in range(100))
    assert not any(should_sample(f"t{i}", 0.0) for i in range(100))


def test_cache_key_normalises_input_and_separates_versions():
    c = ResponseCache(ttl_s=10)
    k = c.key("v1", "m", "Hello  World")
    assert k == c.key("v1", "m", "hello world")
    assert k != c.key("v2", "m", "hello world") and k != c.key("v1", "m2", "hello world")
    c.put(k, "ans", now=0)
    assert c.get(k, now=5) == "ans" and c.get(k, now=11) is None
    assert (c.hits, c.misses) == (1, 1)


def test_solution_changed_fields_and_promotion():
    reg = PromptRegistry()
    a = reg.register("p", "T", "m", {"temperature": 0.2})
    b = reg.register("p", "T", "m2", {"temperature": 0.7, "max_tokens": 100})
    assert changed_fields(a, b) == ["model", "params.max_tokens", "params.temperature"]
    base = [0.8] * 30
    g = promote_if_passes(reg, "p", 2, base, [0.75] * 30)
    assert not g["pass"] and ("p", "staging") not in reg.aliases
    g = promote_if_passes(reg, "p", 2, base, [0.85] * 30)
    assert g["pass"] and reg.get("p", "staging") is b


def test_solution_category_gate_catches_hidden_regression():
    rng = np.random.default_rng(1)
    base = np.clip(rng.normal(0.75, 0.15, 60), 0, 1)
    cand = base.copy()
    cand[:20] -= 0.10
    cand[20:] += 0.06
    cats = ["refunds"] * 20 + ["shipping"] * 40
    r = category_gate(list(base), list(np.clip(cand, 0, 1)), cats)
    assert r["overall"]["pass"] and r["failing"] == ["refunds"] and not r["pass"]


def test_solution_allocate_sampling():
    traffic = {"chat": 100_000, "search": 20_000, "export": 300}
    rates = allocate_sampling(traffic, 2_000, 200)
    expected = sum(rates[f] * n for f, n in traffic.items())
    assert expected == pytest.approx(2_000)
    assert rates["export"] * 300 >= 200
    assert rates["chat"] > 0 and rates["chat"] < 0.02
    with pytest.raises(ValueError):
        allocate_sampling(traffic, 100, 200)


def test_semantic_cache_threshold_trade_off():
    from llmops import make_query_stream, semantic_cache_replay
    emb, ans = make_query_stream(600, seed=4)
    loose, tight = semantic_cache_replay(emb, ans, 0.8), semantic_cache_replay(emb, ans, 0.99)
    assert loose["hit_rate"] >= tight["hit_rate"] and loose["wrong_share"] >= tight["wrong_share"]
    assert np.allclose(np.linalg.norm(emb, axis=1), 1)
    same = np.ones((3, 2)) / np.sqrt(2)
    assert semantic_cache_replay(same, np.array([0, 0, 1]), 0.9) == {"hit_rate": 2 / 3, "wrong_share": 0.5}


def test_cascade_ends_and_monotone_cost():
    from llmops import cascade
    d = np.random.default_rng(0).beta(2, 3, 2000)
    none, allx = cascade(d, 0.0, 0.1, 1.0), cascade(d, 1.01, 0.1, 1.0)
    assert none["escalated"] == 0 and none["cost"] == pytest.approx(0.1)
    assert allx["escalated"] == 1 and allx["cost"] == pytest.approx(1.1)
    costs = [cascade(d, t, 0.1, 1.0)["cost"] for t in (0.2, 0.4, 0.6, 0.8)]
    assert costs == sorted(costs) and allx["accuracy"] > none["accuracy"]


def test_psi():
    from llmops import psi
    a = {"x": 50, "y": 50}
    assert psi(a, a) == 0
    expected = (0.7 - 0.5) * np.log(0.7 / 0.5) + (0.3 - 0.5) * np.log(0.3 / 0.5)
    assert psi(a, {"x": 70, "y": 30}) == pytest.approx(expected)
    assert psi(a, {"x": 50, "y": 50, "z": 50}) > 0.25


def test_tenant_budget():
    from llmops import TenantBudget
    b = TenantBudget(rate_per_min=60, burst=2, monthly_usd=1.0)
    assert [b.admit(0, 0.1) for _ in range(3)] == ["ok", "ok", "rate_limited"]
    assert b.admit(1.0, 0.1) == "ok"                      # one second refills one request
    assert b.admit(100, 0.75) == "over_budget" and b.spent == pytest.approx(0.3)


def test_cheapest_threshold():
    from llmops import cascade
    from llmops_solutions import cheapest_threshold_for_accuracy
    d = np.random.default_rng(3).beta(2, 3, 5000)
    th, r = cheapest_threshold_for_accuracy(d, 0.72, 0.1, 1.0)
    assert r["accuracy"] >= 0.72 and r["cost"] < 1.0
    assert cascade(d, max(th - 0.01, 0), 0.1, 1.0)["accuracy"] < 0.72 or th == 0
    assert cheapest_threshold_for_accuracy(d, 0.99, 0.1, 1.0) is None
