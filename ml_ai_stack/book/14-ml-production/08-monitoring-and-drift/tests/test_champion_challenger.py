import threading

import numpy as np
import pytest
from scipy import stats

from champion_challenger import ShadowRunner, paired_t_test, simulate_losses, simulate_power, welch_t_test


def test_tests_match_scipy():
    rng = np.random.default_rng(0)
    a, b = simulate_losses(200, 0.1, rng)
    diff, t, p = paired_t_test(a, b)
    ref = stats.ttest_rel(a, b)
    assert diff == pytest.approx((a - b).mean()) and t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)
    diff, t, p = welch_t_test(a[:100], b[100:])
    ref = stats.ttest_ind(a[:100], b[100:], equal_var=False)
    assert t == pytest.approx(ref.statistic) and p == pytest.approx(ref.pvalue)


def test_paired_design_needs_far_fewer_requests():
    paired, ab = simulate_power(100, 0.1, reps=150)
    assert paired > 0.85 and ab < 0.2


def test_both_designs_keep_their_level_without_a_true_gain():
    paired, ab = simulate_power(400, 0.0, reps=400)
    assert paired < 0.10 and ab < 0.10


def test_power_rises_with_traffic():
    p = [simulate_power(n, 0.1, reps=100)[1] for n in (100, 1600, 6400)]
    assert p[0] < p[1] < p[2]


def test_challenger_exception_does_not_change_the_response():
    def bad(x):
        raise ValueError("boom")
    runner = ShadowRunner(lambda x: x + 1, bad)
    assert runner.handle("r1", 1) == 2
    log = runner.drain()
    assert log[0]["challenger_output"] is None and "ValueError: boom" in log[0]["challenger_error"]
    assert log[0]["champion_output"] == 2 and log[0]["request_id"] == "r1"


def test_response_returns_before_the_challenger_finishes():
    gate, started = threading.Event(), threading.Event()

    def slow(x):
        started.set()
        gate.wait(5)
        return -x
    runner = ShadowRunner(lambda x: x, slow)
    assert runner.handle("r", 7) == 7            # returned while the challenger is still blocked
    assert started.wait(5) and runner.log == []
    gate.set()
    assert runner.drain()[0]["challenger_output"] == -7


def test_side_effect_once_per_request_and_champion_only():
    effects = []
    runner = ShadowRunner(lambda x: ("champion", x), lambda x: ("challenger", x), sample_rate=1.0,
                          side_effect=lambda rid, out: effects.append((rid, out)))
    for i in range(10):
        runner.handle(f"r{i}", i)
    runner.drain()
    assert len(effects) == 10 and all(out[0] == "champion" for _, out in effects)
    assert len(runner.log) == 10


def test_sampling_fraction_and_determinism():
    runner = ShadowRunner(lambda x: x, lambda x: x, sample_rate=0.3)
    flags = [runner.sampled(f"id-{i}") for i in range(20000)]
    assert abs(np.mean(flags) - 0.3) < 0.01
    assert flags == [runner.sampled(f"id-{i}") for i in range(20000)]
    assert not any(ShadowRunner(lambda x: x, lambda x: x, sample_rate=0.0).sampled(f"id-{i}") for i in range(100))
    assert all(ShadowRunner(lambda x: x, lambda x: x, sample_rate=1.0).sampled(f"id-{i}") for i in range(100))
