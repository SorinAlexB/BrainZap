"""Tests for chapter 14.9: DAG runner, cache, CI checks and the exercise solutions."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.linear_model import LogisticRegression

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from ml_ci_checks import (RetrainPolicy, can_overfit_tiny_batch, canary_rollout, canary_route,  # noqa: E402
                          check_schema, directional_rate, invariance_flip_rate,
                          paired_bootstrap_gain, shadow_agreement, slice_gate, split_overlap)
from pipeline_dag import (Cache, CycleError, Pipeline, Task, code_fingerprint, digest,  # noqa: E402
                          to_mermaid)
import pipeline_ci_solutions as sol  # noqa: E402


def counting_pipeline():
    calls = []

    def a(k):
        calls.append("a")
        return k

    def b(x):
        calls.append("b")
        return x + 1

    def c(x, y):
        calls.append("c")
        return x + y

    def d(z):
        calls.append("d")
        return z * 2

    pipe = Pipeline([Task("a", a, params={"k": 1}), Task("b", b, ["a"]),
                     Task("c", c, ["a", "b"]), Task("d", d, ["c"], {})])
    return pipe, calls


def test_topological_order_respects_dependencies():
    pipe, _ = counting_pipeline()
    pos = {n: i for i, n in enumerate(pipe.order)}
    for t in pipe.tasks.values():
        for d in t.deps:
            assert pos[d] < pos[t.name]


def test_cycle_unknown_and_duplicate_rejected():
    f = lambda *a: 0  # noqa: E731
    with pytest.raises(CycleError):
        Pipeline([Task("a", f, ["b"]), Task("b", f, ["a"])])
    with pytest.raises(ValueError):
        Pipeline([Task("a", f, ["zzz"])])
    with pytest.raises(ValueError):
        Pipeline([Task("a", f), Task("a", f)])


def test_levels_and_downstream():
    pipe, _ = counting_pipeline()
    assert pipe.levels() == [["a"], ["b"], ["c"], ["d"]]
    assert pipe.downstream("b") == {"c", "d"}
    assert pipe.downstream("d") == set()
    assert "a --> b" in to_mermaid(pipe)


def test_second_run_is_fully_cached_and_parameter_change_reruns_downstream_only():
    pipe, calls = counting_pipeline()
    cache = Cache()
    pipe.run(cache)
    assert calls == ["a", "b", "c", "d"]
    r = pipe.run(cache)
    assert calls == ["a", "b", "c", "d"] and set(r.status.values()) == {"cached"}
    r = pipe.run(cache, {"a": {"k": 5}})
    assert r.ran() == ["a", "b", "c", "d"]
    assert r.outputs["d"] == (5 + 6) * 2


def test_early_cutoff():
    def src(k):
        return k % 2          # many k give the same output

    def down(x):
        return x * 10

    pipe = Pipeline([Task("src", src, params={"k": 2}), Task("down", down, ["src"])])
    cache = Cache()
    pipe.run(cache)
    r = pipe.run(cache, {"src": {"k": 4}})
    assert r.status == {"src": "ran", "down": "cached"}


def test_failure_skips_dependents_but_not_independent_branches():
    def ok():
        return 1

    def bad(x):
        raise RuntimeError("boom")

    pipe = Pipeline([Task("ok", ok), Task("bad", bad, ["ok"]), Task("after", bad, ["bad"]),
                     Task("side", lambda x: x, ["ok"])])
    r = pipe.run(Cache())
    assert r.status == {"ok": "ran", "bad": "failed", "after": "skipped", "side": "ran"}
    assert "boom" in r.errors["bad"] and not r.ok()


def test_disk_cache_roundtrip(tmp_path):
    pipe, calls = counting_pipeline()
    pipe.run(Cache(tmp_path))
    n = len(calls)
    r = pipe.run(Cache(tmp_path))                 # a fresh object, same directory
    assert len(calls) == n and set(r.status.values()) == {"cached"}


def test_digest_and_fingerprint():
    assert digest({"a": 1, "b": [1, 2]}) == digest({"b": [1, 2], "a": 1})
    assert digest(np.arange(3)) != digest(np.arange(3.0))
    assert digest([1, 2]) != digest((1, 2))
    f1 = lambda x: x + 1  # noqa: E731
    f2 = lambda x: x + 2  # noqa: E731
    assert code_fingerprint(f1) == code_fingerprint(lambda x: x + 1)
    assert code_fingerprint(f1) != code_fingerprint(f2)


_HELPER_SCALE = {"k": 2}


def _helper(x):
    return x * _HELPER_SCALE["k"]


def _task_calls_helper(x):
    return _helper(x)


def test_code_fingerprint_limitation_helpers_and_globals_are_not_hashed(monkeypatch):
    """Documented limitation: editing a called function or a global does not change the key."""
    before = code_fingerprint(_task_calls_helper)
    monkeypatch.setitem(_HELPER_SCALE, "k", 3)                    # a global the helper reads
    monkeypatch.setattr(sys.modules[__name__], "_helper", lambda x: x * 100)   # a different helper
    assert code_fingerprint(_task_calls_helper) == before
    cache = Cache()
    pipe = Pipeline([Task("t", _task_calls_helper, params={"x": 5})])
    assert pipe.run(cache).outputs["t"] == 500                    # computed with the patched helper
    monkeypatch.setattr(sys.modules[__name__], "_helper", lambda x: x * 7)
    r = pipe.run(cache)
    assert r.status["t"] == "cached" and r.outputs["t"] == 500      # stale: the new helper was never run


def test_check_schema():
    df = pd.DataFrame({"age": [30, -1], "c": ["a", "z"], "extra": [1, 2]})
    out = check_schema(df, {"age": {"kind": "number", "min": 0}, "c": {"kind": "string", "allowed": {"a"}}})
    assert out == ["age: 1 values below 0", "c: unexpected values ['z']", "unexpected columns: ['extra']"]
    assert check_schema(pd.DataFrame({"x": [1.0, 2.0]}), {"x": {"kind": "number"}}) == []
    assert check_schema(pd.DataFrame({"x": [1]}), {"y": {}}) == ["y: missing column", "unexpected columns: ['x']"]
    assert split_overlap([1, 2, 3], [3, 4]) == 1


def test_behavioural_helpers():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(500, 2))
    y = (X[:, 0] > 0).astype(int)
    m = LogisticRegression().fit(X, y)
    assert directional_rate(lambda A: m.predict_proba(A)[:, 1], X, 0, 0.5, "up") == 1.0
    assert directional_rate(lambda A: m.predict_proba(A)[:, 1], X, 0, 0.5, "down") == 0.0
    assert invariance_flip_rate(m.predict, X, lambda A: A) == 0.0
    assert invariance_flip_rate(m.predict, X, lambda A: -A) > 0.5
    assert can_overfit_tiny_batch(lambda: LogisticRegression(C=1000, max_iter=1000), X, y)


def test_gates_and_bootstrap():
    assert slice_gate({"a": 0.9, "b": 0.7}, {"a": 0.9, "b": 0.8, "c": 0.5}, 0.05) == ["b", "c"]
    rng = np.random.default_rng(1)
    old = rng.random(4000) < 0.8
    gain, lo, hi = paired_bootstrap_gain(old, old)
    assert gain == lo == hi == 0.0
    better = old | (rng.random(4000) < 0.1)
    gain, lo, hi = paired_bootstrap_gain(better, old)
    assert lo > 0 and lo < gain < hi


def test_retrain_policy_each_trigger_alone():
    p = RetrainPolicy()
    assert p.decide(0.0, 1, 0, 0.0) == (False, [])
    assert p.decide(0.3, 1, 0, 0.0)[0] and p.decide(0.0, 31, 0, 0.0)[0]
    assert p.decide(0.0, 1, 10_000, 0.0)[0] and p.decide(0.0, 1, 0, 0.05)[0]
    assert len(p.decide(0.3, 31, 10_000, 0.05)[1]) == 4


def test_canary_routing_share_and_stability():
    ids = [f"u{i}" for i in range(20_000)]
    share = np.mean([canary_route(i, 0.1) == "canary" for i in ids])
    assert abs(share - 0.1) < 0.01
    assert canary_route("x", 0.0) == "stable" and canary_route("x", 1.0) == "canary"
    assert shadow_agreement(np.array([1, 2]), np.array([1, 3])) == 0.5


def test_canary_rollout_promotes_and_rolls_back():
    ok, log = canary_rollout(0.08, 0.08, [0.01, 0.1, 0.5], 200_000)
    assert ok == "promoted" and len(log) == 3
    bad, log = canary_rollout(0.08, 0.12, [0.01, 0.1, 0.5], 200_000)
    assert bad.startswith("rolled back") and len(log) < 3
    with pytest.raises(ValueError):
        canary_rollout(0.08, 0.08, [1.0], 1000)


def test_workflow_file_structure():
    wf = yaml.safe_load((HERE / "data" / "ml_ci.yml").read_text())
    assert set(wf[True]) == {"pull_request", "push", "schedule", "workflow_dispatch"}
    assert wf["jobs"]["train-and-gate"]["needs"] == "test"
    assert wf["permissions"] == {"contents": "read"}


# ---- exercise solutions ------------------------------------------------------

def test_critical_path():
    pipe, _ = counting_pipeline()
    assert sol.critical_path(pipe) == ["a", "b", "c", "d"]
    f = lambda *a: 0  # noqa: E731
    wide = Pipeline([Task("r", f), Task("x", f, ["r"]), Task("y", f, ["r"]), Task("z", f, ["x", "y"])])
    path = sol.critical_path(wide)
    assert len(path) == len(wide.levels()) == 3 and path[0] == "r" and path[-1] == "z"


def test_stale_cache_demo():
    assert sol.stale_cache_demo() == ((10, 10), (10, 15))


def test_release_decision():
    base = {"a": 0.9, "b": 0.8}
    assert sol.release_decision({"a": 0.92, "b": 0.82}, base, 0.02, 0.01) == (True, [])
    ok, why = sol.release_decision({"a": 0.95, "b": 0.7}, base, 0.02, -0.001)
    assert not ok and why == ["gain not distinguishable from zero", "slice b regressed"]


def test_ramp_has_no_violations():
    ids = [f"user{i}" for i in range(5000)]
    assert sol.ramp_violations(ids, 0.05, 0.25) == 0
    assert sol.ramp_violations(ids, 0.25, 0.05) > 0        # shrinking the canary does drop ids


def test_rerun_time():
    f = lambda *a: 0  # noqa: E731
    pipe = Pipeline([Task("load", f), Task("feat", f, ["load"]), Task("train", f, ["feat"]),
                     Task("base", f, ["feat"]), Task("gate", f, ["train", "base"])])
    s = {"load": 10, "feat": 5, "train": 60, "base": 1, "gate": 1}
    assert sol.rerun_time(pipe, s, "load") == 10 + 5 + 60 + 1
    assert sol.rerun_time(pipe, s, "train") == 61
    assert sol.rerun_time(pipe, s, "base") == 2
