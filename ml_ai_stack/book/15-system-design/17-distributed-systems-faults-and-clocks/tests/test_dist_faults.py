import math

import pytest

from clocks_sim import (commit_order_errors, drift_seconds, lww_loss_rate, lww_trial, max_divergence, ntp_estimate,
                        ntp_exchange)
from dist_faults import (CAUSES, PhiAccrualDetector, Storage, call_outcomes, false_alarms, heartbeat_trace,
                         lease_scenario, om1, om1_violations, rtt_samples, timeout_tradeoff)
from dist_faults_solutions import (corruption_threshold, executed_share, lamport_lww_final, ntp_worst_error,
                                   resync_interval)


def test_call_outcomes_counts_and_hidden_truth():
    r = call_outcomes(5000, seed=3)
    assert sum(r["seen"].values()) == 5000 and sum(r["cause"].values()) == 5000
    assert set(r["cause"]) <= set(CAUSES) | {"ok"}
    assert r["seen"]["response"] == r["cause"]["ok"]
    assert 0 < r["executed_on_timeout"] < r["timeouts"]            # some timeouts hide executed requests
    assert call_outcomes(5000, seed=3)["cause"] == r["cause"]       # deterministic


def test_timeout_tradeoff_monotone():
    rows = timeout_tradeoff(rtt_samples(5000, 1), [0.05, 0.1, 0.2, 0.5])
    rates = [f for _, f, _ in rows]
    assert rates == sorted(rates, reverse=True) and rates[0] > 0.3 and rates[-1] < 0.01
    assert [d for *_, d in rows] == [0.05, 0.1, 0.2, 0.5]


def test_rtt_grows_with_load():
    low = sorted(rtt_samples(5000, 0, rho=0.2))[4500]
    high = sorted(rtt_samples(5000, 0, rho=0.9))[4500]
    assert high > 3 * low


def test_phi_rises_with_silence_and_adapts():
    d = PhiAccrualDetector()
    for i in range(60):
        d.heartbeat(i + 0.02 * (i % 5))
    phis = [d.phi(d.last + s) for s in (0.9, 1.0, 1.1, 1.2, 1.4)]
    assert phis == sorted(phis) and phis[0] < 1 and phis[-1] > 8
    assert math.isclose(d.phi(d.last + d.suspect_after(6)), 6, abs_tol=0.01)
    noisy = PhiAccrualDetector()
    t = 0.0
    for i in range(60):
        t += 1 + (0.5 if i % 2 else -0.5)
        noisy.heartbeat(t)
    assert noisy.suspect_after(6) > d.suspect_after(6)               # more jitter, longer tolerated silence


def test_accrual_beats_fixed_timeout_after_slowdown():
    tr = heartbeat_trace(seed=1)
    p = false_alarms(tr, "phi", 8)
    f = false_alarms(tr, "fixed", p["delay_before"])
    assert p["false_alarms"] * 10 < f["false_alarms"]


def test_drift_and_divergence():
    assert math.isclose(drift_seconds(200, 86400), 17.28)
    assert math.isclose(max_divergence(200, -200, 30, 300), 400e-6 * 30, rel_tol=0.05)


def test_ntp_exact_when_symmetric_and_bounded_otherwise():
    off, delay = ntp_estimate(*ntp_exchange(0.5, 0.01, 0.01))
    assert math.isclose(off, -0.5, abs_tol=1e-9) and math.isclose(delay, 0.02, abs_tol=1e-9)
    off2, _ = ntp_estimate(*ntp_exchange(0.5, 0.03, 0.01))
    assert math.isclose(abs(off2 + 0.5), 0.01, abs_tol=1e-9)         # half the 20 ms asymmetry


def test_lww_loses_later_write_under_skew_lamport_never():
    assert lww_trial(0.0, 0.01, False) and not lww_trial(0.05, 0.01, False)
    assert lww_loss_rate(0.0, 0.02, 3000, 0) == 0
    assert 0.3 < lww_loss_rate(0.01, 0.02, 5000, 0) < 0.5
    assert lww_loss_rate(0.2, 0.02, 2000, 0) > 0.99
    assert lww_loss_rate(0.2, 0.02, 2000, 0, use_lamport=True) == 0


def test_commit_wait_prevents_misordering_at_cost_of_two_epsilon():
    a = commit_order_errors(0.007, 5000, 0, False)
    b = commit_order_errors(0.007, 5000, 0, True)
    assert a["misordered"] > 0.2 and b["misordered"] == 0
    assert math.isclose(b["mean_wait"], 0.014, rel_tol=1e-3)


def test_lease_bug_and_fencing():
    assert not lease_scenario(2)["corrupted"] and not lease_scenario(8)["corrupted"]
    assert lease_scenario(12)["corrupted"]
    fenced = lease_scenario(12, fencing=True)
    assert not fenced["corrupted"] and fenced["final"] == "from client 2" and len(fenced["rejected"]) == 1
    s = Storage(fencing=True)
    assert s.write(0, "a", 5, "x") and not s.write(1, "b", 4, "y") and s.data == "x"


def test_byzantine_three_fails_four_holds():
    assert len(om1_violations(3)) > 0
    assert om1_violations(4) == []
    assert om1(4, None, 1, ()) == [1, 1, 1]
    assert om1(4, 0, 1, (0, 1, 0)) == [0, 0, 0]                       # a lying commander still gets agreement


def test_solutions():
    assert executed_share(0.1, 5000) != executed_share(1.0, 5000)
    assert math.isclose(resync_interval(200, -200, 0.005), 12.5)
    assert 1.0 < corruption_threshold() <= 10.0
    worst, ok = ntp_worst_error(500)
    assert ok and worst > 0.01
    for seed in range(30):
        kept, last = lamport_lww_final(8, 4, seed)
        assert kept == last
