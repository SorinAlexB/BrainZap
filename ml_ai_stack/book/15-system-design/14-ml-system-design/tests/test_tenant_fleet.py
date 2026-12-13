"""Tests for 15.14 step 4 (label window, funnel) and step 8 (per-tenant fleet)."""
import numpy as np
import pytest

from credit_labels import funnel, make_loans, window_label_stats
from tenant_fleet import (DiscountedThompson, Fleet, assign_pull, assign_push, choose_action, contract_errors,
                          make_tenant_data, run_switching)


def test_contract_rejects_retyped_and_missing_columns():
    good = make_tenant_data(1)[0]
    assert contract_errors(good) == []
    assert "float64" in contract_errors(make_tenant_data(1, schema_ok=False)[0])[0]
    assert contract_errors(good.drop(columns=["item"])) == ["missing column 'item'"]


def test_bad_tenant_fails_alone_and_others_are_promoted():
    ids = [f"t{i}" for i in range(6)]
    f = Fleet(ids)
    data = {t: make_tenant_data(i)[0] for i, t in enumerate(ids)}
    data["t2"] = make_tenant_data(2, schema_ok=False)[0]
    c = f.run_round(data)
    assert c["schema_error"] == 1 and c["promoted"] == 5 and f.t["t2"]["version"] == 0


def test_frozen_tenants_never_change_version_and_off_tenants_recommend_nothing():
    ids = ["a", "b", "c"]
    f = Fleet(ids)
    f.run_round({t: make_tenant_data(i)[0] for i, t in enumerate(ids)})
    f.set_state("a", "freeze"); f.set_state("b", "off")
    before, topk = f.t["a"]["version"], list(f.t["a"]["topk"])
    f.run_round({t: make_tenant_data(i, batch=2, shift=0.3)[0] for i, t in enumerate(ids)})
    assert f.t["a"]["version"] == before and list(f.t["a"]["topk"]) == topk
    assert f.recommend("b") == [] and f.health() == {"share_frozen": 1 / 3, "share_off": 1 / 3}
    with pytest.raises(ValueError):
        f.set_state("a", "paused")


def test_gate_refuses_candidate_that_is_not_better():
    f = Fleet(["x"])
    f.run_round({"x": make_tenant_data(0)[0]})
    first = f.t["x"]["version"]
    counts = [f.run_round({"x": make_tenant_data(0, batch=b)[0]}) for b in range(1, 12)]
    assert sum(c["kept"] for c in counts) >= 1 and f.t["x"]["version"] < first + 11


def test_margin_ranking_beats_click_ranking_on_margin_and_nothing_is_allowed():
    r = np.random.default_rng(3)
    cheap = np.arange(20) < 10
    p = np.where(cheap, r.uniform(.08, .12, 20), r.uniform(.02, .05, 20))
    m = np.where(cheap, r.uniform(.5, 1.5, 20), r.uniform(6, 10, 20))
    by_click, by_margin = choose_action(p, m, 5, 0.0, "clicks"), choose_action(p, m, 5, 0.0, "margin")
    assert p[by_click].sum() > p[by_margin].sum() and (p * m)[by_margin].sum() > (p * m)[by_click].sum()
    assert choose_action(p * 0.01, m, 5, show_cost=0.5) == []


def test_push_split_is_exact_and_pull_is_sticky_but_uneven():
    assert np.bincount(assign_push(np.arange(201))).tolist() == [101, 100]
    arms = [assign_pull(c) for c in range(200)]
    assert arms == [assign_pull(c) for c in range(200)] and sum(arms) != 100


def test_discounted_sampler_recovers_after_the_switch_better_than_plain():
    plain = np.mean([run_switching(1.0, 4000, 1000, s)["share_best_after_switch"] for s in range(10)])
    disc = np.mean([run_switching(0.999, 4000, 1000, s)["share_best_after_switch"] for s in range(10)])
    assert disc > plain + 0.05
    b = DiscountedThompson(2, 0.9); b.update(0, 1)
    assert b.a[0] == 2.0 and b.a[1] == 1.0


def test_label_window_trades_delay_for_fidelity():
    o, bad, mtb = make_loans()
    s = {w: window_label_stats(o, bad, mtb, 36, w) for w in (3, 12, 24)}
    assert s[3]["labelled_loans"] > s[12]["labelled_loans"] > s[24]["labelled_loans"]
    assert s[3]["eventual_bads_missed"] > s[12]["eventual_bads_missed"] > s[24]["eventual_bads_missed"]
    assert s[24]["bad_rate_labelled"] > 0.07


def test_funnel_beats_random_and_underwrites_fewer():
    r = np.random.default_rng(1); n = 8000
    bad = r.random(n) < 0.08
    latent = bad * 1.0 + r.normal(0, 0.9, n)
    out = funnel(latent + r.normal(0, 0.9, n), latent + r.normal(0, 0.3, n), bad, 0.5, 0.3)
    assert out["bad_rate_approved"] < bad.mean() / 2 and out["underwritten_share"] == 0.5


def test_solution_shortest_window_meets_both_conditions():
    from mlsysdesign_solutions import shortest_window
    w = shortest_window()
    o, bad, mtb = make_loans()
    s = window_label_stats(o, bad, mtb, 36.0, w)
    assert s["eventual_bads_missed"] <= 0.10 and s["labelled_loans"] >= 8000
    assert window_label_stats(o, bad, mtb, 36.0, w - 1)["eventual_bads_missed"] > 0.10
    assert shortest_window(min_labelled=19_000) is None


def test_solution_frozen_but_stale_reports_without_retraining():
    from mlsysdesign_solutions import frozen_but_stale
    f = Fleet(["a", "b"])
    f.run_round({t: make_tenant_data(i)[0] for i, t in enumerate("ab")})
    f.set_state("a", "freeze")
    v = f.t["a"]["version"]
    new = {t: make_tenant_data(i, batch=3, shift=0.5)[0] for i, t in enumerate("ab")}
    assert frozen_but_stale(f, new, floor=1.0) == ["a"] and frozen_but_stale(f, new, floor=0.0) == []
    assert f.t["a"]["version"] == v


def test_solution_discount_table_shape_and_stable_world():
    from mlsysdesign_solutions import discount_table
    rows = discount_table([1.0, 0.999], seeds=4)
    assert len(rows) == 2 and rows[1][1] > rows[0][1] and rows[0][2] > 0.8
