import math
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE / "src"))
sys.path.insert(0, str(HERE / "solutions"))

from llm_cost import (LARGE, SMALL, ExactCache, SemanticCache, Usage, agent_loop_input_closed_form,  # noqa: E402
                      agent_loop_usage, batch_throughput, cost, estimate_tokens, evaluate_strategy,
                      lognormal_latencies, make_queries, monthly_cost, percentile, request_latency,
                      required_concurrency)
import cost_latency_solutions as sol  # noqa: E402


def test_cost_formula_and_multipliers():
    u = Usage(input_tokens=1_000_000, output_tokens=1_000_000)
    assert cost(u, SMALL) == pytest.approx(0.25 + 1.25)
    assert cost(u, LARGE) == pytest.approx(4 + 20)
    assert cost(Usage(cache_write_tokens=1_000_000), LARGE) == pytest.approx(4 * 1.25)
    assert cost(Usage(cache_read_tokens=1_000_000), LARGE) == pytest.approx(4 * 0.1)
    assert cost(u, LARGE, batch=True) == pytest.approx(12.0)
    assert cost(Usage(), LARGE) == 0
    assert (Usage(1, 2, 3, 4) + Usage(10, 20, 30, 40)) == Usage(11, 22, 33, 44)


def test_estimate_tokens():
    assert estimate_tokens("a" * 40) == 10 and estimate_tokens("abc") == 1 and estimate_tokens("") == 0


def test_agent_loop_matches_closed_form_and_is_quadratic():
    for n in [1, 2, 7, 20]:
        assert agent_loop_usage(2000, 300, 150, n).input_tokens == agent_loop_input_closed_form(2000, 300, 150, n)
    assert agent_loop_input_closed_form(2000, 300, 150, 20) == 131_500
    small, big = agent_loop_input_closed_form(0, 100, 0, 10), agent_loop_input_closed_form(0, 100, 0, 20)
    assert big / small == pytest.approx(210 / 55)


def test_cached_agent_loop_conserves_tokens():
    plain = agent_loop_usage(2000, 300, 150, 15)
    cached = agent_loop_usage(2000, 300, 150, 15, cache=True)
    assert cached.input_tokens == 0
    assert cached.cache_write_tokens + cached.cache_read_tokens == plain.input_tokens
    assert cached.output_tokens == plain.output_tokens
    # one step: everything is written, nothing is read, so caching costs 25% more input
    one_plain, one_cached = agent_loop_usage(2000, 300, 150, 1), agent_loop_usage(2000, 300, 150, 1, cache=True)
    assert one_cached.cache_read_tokens == 0 and cost(one_cached, LARGE) > cost(one_plain, LARGE)
    assert cost(cached, LARGE) < cost(plain, LARGE)


def test_latency_model():
    r = request_latency(2000, 50)
    assert r["ttft"] == pytest.approx(0.2 + 2000 / 5000)
    assert r["total"] == pytest.approx(r["ttft"] + 49 / 50)
    assert request_latency(100, 0)["total"] == request_latency(100, 0)["ttft"]
    assert request_latency(100_000, 1)["ttft"] > request_latency(100, 1)["ttft"]


def test_percentile_matches_numpy_and_littles_law():
    lat = lognormal_latencies(5000, 1.2, 0.6, seed=3)
    for q in (50, 95, 99):
        assert percentile(lat, q) == pytest.approx(np.percentile(lat, q))
    assert np.mean(lat) > np.median(lat)
    assert required_concurrency(20, 6.6) == pytest.approx(132)


def test_exact_cache_lru_ttl_and_normalisation():
    t = [0.0]
    c = ExactCache(capacity=2, ttl_s=10, clock=lambda: t[0])
    c.put("Hello   World", "x")
    assert c.get("hello world") == "x"
    c.put("b", "1")
    c.get("hello world")                       # touch: b becomes the least recently used
    c.put("c", "2")
    assert c.get("b") is None and c.get("hello world") == "x"
    t[0] = 11.0
    assert c.get("hello world") is None
    assert c.hits == 3 and c.misses == 2


def test_semantic_cache_threshold_and_false_hit():
    sem = SemanticCache(threshold=0.8)
    sem.put("How do I reset my password?", "A")
    assert sem.get("how do I reset my password")[0] == "A"
    assert sem.get("How do I reset my router?")[0] == "A"            # false hit, as in the chapter
    assert sem.get("what is the weather") is None
    strict = SemanticCache(threshold=0.99)
    strict.put("How do I reset my password?", "A")
    assert strict.get("How do I reset my router?") is None


def test_batching_throughput_rises_and_saturates():
    ts = [batch_throughput(b)["throughput_per_s"] for b in (1, 8, 64, 1024)]
    assert ts == sorted(ts) and ts[-1] < 1 / 0.02
    assert batch_throughput(10, 1.0, 0.1)["batch_time_s"] == pytest.approx(2.0)


def test_strategies_ordering():
    qs = make_queries(1000, 0.3, seed=0)
    res = {s: evaluate_strategy(qs, s) for s in ("small", "large", "route", "cascade")}
    assert res["small"]["cost_per_1k"] < res["cascade"]["cost_per_1k"] < res["route"]["cost_per_1k"] < res["large"]["cost_per_1k"]
    assert res["small"]["accuracy"] < res["route"]["accuracy"] < res["large"]["accuracy"] + 0.02
    assert res["large"]["cost_per_1k"] / res["small"]["cost_per_1k"] == pytest.approx(16.0)
    with pytest.raises(ValueError):
        evaluate_strategy(qs, "nope")


def test_monthly_cost_levers_are_monotone():
    base = monthly_cost(50_000, 3000, 300, LARGE)
    assert base["monthly_usd"] == pytest.approx(27_000) and base["saving"] == pytest.approx(0)
    for kw in (dict(cached_prefix_tokens=2500, cache_hit_rate=0.9), dict(response_cache_hit_rate=0.15), dict(batch_fraction=0.2)):
        assert monthly_cost(50_000, 3000, 300, LARGE, **kw)["monthly_usd"] < base["monthly_usd"]
    assert monthly_cost(50_000, 3000, 300, LARGE, response_cache_hit_rate=0.5)["model_calls"] == pytest.approx(750_000)
    assert monthly_cost(50_000, 3000, 300, LARGE, cached_prefix_tokens=2500, cache_hit_rate=0.0)["monthly_usd"] > base["monthly_usd"]


# ---- solutions ----

def test_solution_cached_call():
    c, u, f = sol.cached_call_cost()
    assert c == pytest.approx(0.0076) and u == pytest.approx(0.022) and f == pytest.approx(2.8947, abs=1e-3)


def test_solution_slots_and_break_even():
    assert sol.slots(30, 4) == 120 and sol.slots(30, 12) == 360
    assert sol.break_even_requests(1.25, 0.1) == 2
    assert sol.break_even_requests(1.0, 0.1) == 2
    assert sol.break_even_requests(2.0, 0.1) == 3
    with pytest.raises(ValueError):
        sol.break_even_requests(1.25, 1.0)


def test_solution_cascade_expected_matches_simulation():
    acc, c = sol.cascade_expected(0.3)
    assert acc == pytest.approx(0.9525375) and c == pytest.approx(0.24)
    sim_acc, sim_cost = sol.simulated_cascade(20000, 0.3)
    assert sim_acc == pytest.approx(acc, abs=0.006) and sim_cost == pytest.approx(c, abs=0.01)


def test_solution_threshold_sweep():
    res = sol.threshold_sweep(sol.PAIRS, [0.3, 0.7, 0.9])
    assert res[0]["recall"] == pytest.approx(0.875) and res[2]["recall"] == 0.0
    assert all(r["precision"] < 1.0 for r in res[:2])


# ---------------------------------------------------------------- hosted API versus self-hosting (Step 8)

def test_weight_memory_for_7b_is_about_14_gb():
    from self_hosting import weights_gb
    assert weights_gb(7, "fp16") == pytest.approx(14.0)
    assert weights_gb(7, "int8") == pytest.approx(7.0) and weights_gb(7, "4bit") == pytest.approx(3.5)


def test_kv_cache_formula_and_grouped_query_ratio():
    from self_hosting import kv_cache_gb
    full = kv_cache_gb(32, 32, 128, 4096, 16)
    assert full == pytest.approx(2 * 32 * 32 * 128 * 4096 * 16 * 2 / 1e9)
    assert kv_cache_gb(32, 8, 128, 4096, 16) == pytest.approx(full / 4)


def test_gpus_needed_rounds_up_with_headroom():
    from self_hosting import gpus_needed
    assert gpus_needed(72.0, 80.0, 0.9) == 1 and gpus_needed(72.1, 80.0, 0.9) == 2


def test_breakeven_closed_form_and_scan_agree_for_one_replica():
    from llm_cost import Price
    from self_hosting import SelfHost, blended_price, breakeven_single_replica, breakeven_volume
    price = Price("test", input=4.0, output=12.0)                  # blended 6.0 per million at 75% input
    host = SelfHost("t", 1, gpu_usd_per_hour=2.0, tokens_per_s_per_replica=5000.0, utilization=1.0, ops_usd_per_month=0.0)
    fixed = host.replica_monthly_usd()
    assert blended_price(price) == pytest.approx(6.0)
    closed = breakeven_single_replica(fixed, 6.0)
    assert closed == pytest.approx(fixed / 6.0)
    scan = breakeven_volume(host, price)
    assert scan == pytest.approx(closed, abs=host.replica_capacity_m_tokens() / 100)
    assert closed <= host.replica_capacity_m_tokens()


def test_cheap_api_is_never_beaten_by_an_idle_replica():
    from llm_cost import Price
    from self_hosting import SelfHost, breakeven_volume
    assert breakeven_volume(SelfHost("t", 1, utilization=0.1), Price("cheap", 0.1, 0.1), limit_m=1e5) is None


def test_monthly_cost_steps_up_with_replicas():
    from self_hosting import SelfHost
    host = SelfHost("t", 1)
    cap = host.replica_capacity_m_tokens()
    assert host.monthly_usd(cap * 0.5) == host.monthly_usd(1.0)
    assert host.monthly_usd(cap * 1.01) == pytest.approx(host.monthly_usd(1.0) + host.replica_monthly_usd())


# ---- goodput and disaggregation

def test_goodput_counts_only_requests_that_meet_both_objectives():
    from goodput_serving import goodput
    results = [(0.5, 0.03), (1.5, 0.03), (0.5, 0.06), (1.0, 0.045), (2.0, 0.1)]       # (ttft, tpot)
    assert goodput(results, 2.0, slo_ttft=1.0, slo_tpot=0.045) == pytest.approx(2 / 2.0)


def test_throughput_rises_with_batch_and_goodput_peaks_then_falls():
    from goodput_serving import batch_sweep
    rows = batch_sweep([4, 16, 64, 128])
    thr = [r["throughput"] for r in rows]
    gp = [r["goodput"] for r in rows]
    assert thr == sorted(thr)
    assert max(gp) > gp[0] and gp[-1] < 0.5 * max(gp) and gp.index(max(gp)) not in (0, len(gp) - 1)
    assert all(r["goodput"] <= r["throughput"] + 1e-9 for r in rows)


def test_pools_remove_the_decode_stall():
    import numpy as np
    from goodput_serving import make_workload, simulate_pools, simulate_shared
    reqs = make_workload(8.0, 60.0, seed=1)
    shared = [x for k in range(4) for x in simulate_shared(reqs[k::4])]
    pools = simulate_pools(reqs, 2, 2)
    assert np.percentile([b for _, b in pools], 95) < 0.8 * np.percentile([b for _, b in shared], 95)
    assert len(shared) == len(pools) == len(reqs)


def test_a_single_long_prefill_stalls_the_decoding_request_on_a_shared_server():
    from goodput_serving import PREFILL_TOK_PER_S, Request, decode_step_s, simulate_shared
    short = Request(0.0, 100, 200)
    long_prompt = Request(0.5, 40_000, 5)
    (_, tpot_alone), = simulate_shared([short])
    both = sorted(simulate_shared([short, long_prompt]))
    assert max(b for _, b in both) > tpot_alone + 0.5 * (40_000 / PREFILL_TOK_PER_S) / 200
    assert tpot_alone == pytest.approx(decode_step_s(1), rel=0.05)


def test_best_split_is_balanced_for_a_balanced_workload():
    from goodput_serving import best_pool_split, make_workload
    reqs = make_workload(8.0, 60.0, seed=2)
    rows = best_pool_split(reqs, 4, 60.0, 1.0, 0.045)
    best = max(rows, key=lambda r: r["goodput"])
    assert best["prefill"] == 2 and len(rows) == 3
