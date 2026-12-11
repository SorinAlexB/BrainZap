import pytest

from app_stack import (LARGE, SMALL, FakeClock, FakeProvider, Gateway, ProviderError, QuotaExceeded, RateLimited, Tracer,
                       detect_complaint, detect_prompt_change, length_drift_test, make_request_log, metric_table,
                       north_star_correlations, prompt_hash, render_tree, route_to_human, simulate_output_lengths,
                       simulate_retries, slowest_span, valid_output)


def test_gateway_falls_back_in_order_and_accounts_cost():
    a = FakeProvider("alpha", SMALL, {2: RateLimited, 3: ProviderError})
    b = FakeProvider("beta", LARGE)
    g = Gateway([a, b], {"k": 1.0})
    providers = [g.complete("k", f"prompt {i}")["provider"] for i in range(4)]
    assert providers == ["alpha", "beta", "beta", "alpha"]
    statuses = [(e["provider"], e["status"]) for e in g.log]
    assert statuses[:5] == [("alpha", "ok"), ("alpha", "RateLimited"), ("beta", "ok"), ("alpha", "ProviderError"), ("beta", "ok")]
    assert g.spent["k"] == pytest.approx(sum(e.get("cost", 0) for e in g.log))
    assert a.calls == 4 and b.calls == 2


def test_gateway_quota_blocks_and_all_failing_raises():
    g = Gateway([FakeProvider("a", LARGE)], {"small": 0.0001})
    g.complete("small", "x " * 40)                       # spends more than the whole allowance
    with pytest.raises(QuotaExceeded):
        g.complete("small", "again")
    with pytest.raises(QuotaExceeded):
        g.complete("unknown-key", "hi")
    dead = Gateway([FakeProvider("a", SMALL, {1: ProviderError}), FakeProvider("b", SMALL, {1: RateLimited})], {"k": 1.0})
    with pytest.raises(ProviderError):
        dead.complete("k", "x")
    assert [e["status"] for e in dead.log] == ["ProviderError", "RateLimited"]


def test_validation_complaints_and_handoff():
    assert valid_output("ANSWER: 42") and not valid_output("ANSWER:") and not valid_output("") and not valid_output("42")
    assert detect_complaint("That's WRONG, let me talk to a person") and not detect_complaint("thanks")
    assert route_to_human(2, "ok") and route_to_human(0, "this is wrong") and not route_to_human(1, "ok")


def test_parallel_retries_are_faster_and_cost_more_than_sequential():
    r = simulate_retries(n=3000)
    assert r["parallel"]["mean_latency"] < r["sequential"]["mean_latency"] and r["parallel"]["p95_latency"] < r["sequential"]["p95_latency"]
    assert r["parallel"]["mean_calls"] == 3 > r["sequential"]["mean_calls"] > 1
    assert r["parallel"]["failed"] == pytest.approx(r["sequential"]["failed"])         # same attempts, same chance that none is valid
    assert r["sequential"]["failed"] == pytest.approx(0.3 ** 3, abs=0.01)


def test_spans_nest_and_totals_add_up():
    clk = FakeClock()
    tr = Tracer(clk)
    with tr.span("request"):
        with tr.span("retrieve"):
            clk.advance(0.1)
        with tr.span("generate") as g:
            clk.advance(1.0)
            g.tokens, g.cost = 500, 0.002
            with tr.span("tool"):
                clk.advance(0.4)
        clk.advance(0.05)
    root = tr.root
    assert [c.name for c in root.children] == ["retrieve", "generate"] and root.children[1].children[0].name == "tool"
    assert root.duration == pytest.approx(1.55) and root.total("tokens") == 500 and root.total("cost") == pytest.approx(0.002)
    assert slowest_span(root).name == "generate" and root.children[1].self_time == pytest.approx(1.0)
    assert root.self_time == pytest.approx(0.05)
    assert len(render_tree(root)) == 4 and render_tree(root)[2].startswith("  generate")


def test_metric_table_breakdown_and_north_star():
    log = make_request_log(3000)
    t = metric_table(log)
    assert t["v2"]["format_failure_rate"] > 2 * t["v1"]["format_failure_rate"]
    assert t["all"]["input_tokens_p95"] > t["all"]["input_tokens_p50"]
    corr = north_star_correlations(log)
    assert corr["format_failure"] < -0.4 and abs(corr["input_tokens"]) < 0.1 and corr["turns"] > 0.2


def test_prompt_hash_and_length_drift():
    h = [prompt_hash("You are helpful.")] * 3 + [prompt_hash("You are helpful. Be brief.")] * 2
    assert detect_prompt_change(h) == [3] and prompt_hash("a") == prompt_hash("a") != prompt_hash("b")
    ref = simulate_output_lengths(2000, 0.0, 1)
    assert not length_drift_test(ref, simulate_output_lengths(2000, 0.0, 2))["drift"]
    assert length_drift_test(ref, simulate_output_lengths(2000, 0.15, 3))["drift"]
