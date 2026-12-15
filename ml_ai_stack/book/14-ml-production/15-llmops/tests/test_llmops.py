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
