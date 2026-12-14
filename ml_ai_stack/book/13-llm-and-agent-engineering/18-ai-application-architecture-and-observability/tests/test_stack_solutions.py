import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "solutions"))
from stack_solutions import (break_even_seconds_value, cost_report, exercise1, exercise2_self_times, exercise5,
                             expected_sequential_calls, first_drift_window)
from app_stack import (LARGE, SMALL, FakeProvider, Gateway, ProviderError, QuotaExceeded, RateLimited,
                       simulate_output_lengths)


def test_expected_calls_formula_matches_simulation():
    r = exercise1()
    assert r["formula"] == pytest.approx(1.39, abs=1e-3) and r["simulated"] == pytest.approx(r["formula"], abs=0.02)
    assert r["no_valid"] == pytest.approx(0.027) and r["simulated_no_valid"] == pytest.approx(0.027, abs=0.006)
    assert expected_sequential_calls(1.0, 5) == 1.0 and expected_sequential_calls(0.5, 1) == 1.0


def test_self_times():
    t = exercise2_self_times()
    assert t == {"request": 0.4, "retrieve": 0.4, "generate": 1.3, "tool": 0.7, "check": 0.2}


def test_cost_report_counts_fallbacks_and_blocks():
    gw = Gateway([FakeProvider("a", SMALL, {2: RateLimited, 4: ProviderError}), FakeProvider("b", LARGE)], {"x": 0.0010, "y": 1.0})
    for key, prompt in [("x", "one"), ("x", "two"), ("y", "three"), ("x", "four"), ("x", "five"), ("y", "six")]:
        try:
            gw.complete(key, prompt)
        except QuotaExceeded:
            pass
    rep = cost_report(gw.log)
    assert rep["x"]["served"] == 3 and rep["x"]["fallbacks"] == 2 and rep["x"]["blocked"] == 1
    assert rep["y"]["served"] == 2 and rep["y"]["fallbacks"] == 0 and rep["y"]["blocked"] == 0
    assert rep["x"]["cost"] + rep["y"]["cost"] == pytest.approx(sum(gw.spent.values()))


def test_rolling_alert_waits_for_a_practical_shift():
    ref = simulate_output_lengths(2000, 0.0, 1)
    stream = np.concatenate([simulate_output_lengths(1000, 0.0, 2), simulate_output_lengths(2000, 0.15, 3)])
    assert first_drift_window(ref, stream, window=500) == 2
    big_ref = simulate_output_lengths(20000, 0.0, 1)
    small_shift = simulate_output_lengths(20000, 0.05, 3)
    assert first_drift_window(big_ref, small_shift, 20000, min_median_shift=0.10) is None
    assert first_drift_window(big_ref, small_shift, 20000, min_median_shift=0.0) == 0


def test_break_even():
    assert break_even_seconds_value(1.0, 2.0, 0.01) == pytest.approx(0.02)
    assert 0.003 < exercise5() < 0.007
