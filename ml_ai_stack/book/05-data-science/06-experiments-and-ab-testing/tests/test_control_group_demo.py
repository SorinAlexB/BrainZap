import numpy as np

from control_group_demo import (before_after_estimate, concurrent_ab_estimate, proxy_validation,
                                simulate_launch)


def test_before_after_is_biased_by_the_trend():
    est = np.mean([before_after_estimate(simulate_launch(seed=s)) for s in range(40)])
    # true effect 0.01; the trend adds 0.002 * 14 = 0.028
    assert 0.03 < est < 0.045


def test_ab_estimate_is_within_two_se_of_truth():
    hits = 0
    for s in range(40):
        diff, se = concurrent_ab_estimate(simulate_launch(seed=s))
        hits += abs(diff - 0.01) < 2 * se
    assert hits >= 36
    diffs = [concurrent_ab_estimate(simulate_launch(seed=s))[0] for s in range(200)]
    assert abs(np.mean(diffs) - 0.01) < 0.001


def test_no_effect_and_no_trend_gives_zero_for_both():
    sim = simulate_launch(trend_per_day=0.0, effect=0.0, users_per_day=20_000, seed=1)
    assert abs(before_after_estimate(sim)) < 0.004
    d, se = concurrent_ab_estimate(sim)
    assert abs(d) < 3 * se


def test_launch_shapes():
    sim = simulate_launch(n_days=10, launch_day=4)
    assert len(sim["treated"]) == 10 and sim["launch_day"] == 4
    assert np.all(sim["n_treated"] + sim["n_control"] == sim["users_per_day"])


def test_proxy_validation_on_a_subset():
    rng = np.random.default_rng(0)
    proxy = rng.gamma(2.0, 30.0, 5000)
    revenue = 0.4 * proxy + rng.normal(0, 10, 5000)
    audited = np.zeros(5000, bool)
    audited[rng.choice(5000, 300, replace=False)] = True
    out = proxy_validation(proxy, revenue, audited)
    assert out["n_audited"] == 300 and out["corr"] > 0.8 and abs(out["slope"] - 0.4) < 0.1
    noise_proxy = rng.normal(size=5000)
    assert abs(proxy_validation(noise_proxy, revenue, audited)["corr"]) < 0.2
