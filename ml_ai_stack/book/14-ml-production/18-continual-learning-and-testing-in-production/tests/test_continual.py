import numpy as np
import pytest

from continual import (canary_release, drifting_stream, evaluate_policy, make_rankers, route_traffic, run_ab,
                       sample_size_per_arm, sessions_to_decide, staleness_curve, team_draft_interleave,
                       two_proportion_z)

STREAM = drifting_stream(days=45, per_day=300)


def test_static_model_decays_and_retraining_helps():
    static, _ = evaluate_policy(STREAM, "static")
    daily, cost_daily = evaluate_policy(STREAM, "stateless")
    stateful, cost_stateful = evaluate_policy(STREAM, "stateful")
    assert static[:5].mean() > static[-5:].mean() + 0.2
    assert daily.mean() > static.mean() + 0.1 and stateful.mean() > static.mean() + 0.1
    assert cost_stateful < cost_daily


def test_staleness_hurts():
    curve = staleness_curve(STREAM, [1, 14], test_days=range(25, 35))
    assert curve[0][1] > curve[1][1]


def test_canary_rolls_back_broken_model_only():
    assert canary_release(0.02, 0.06)[1].startswith("rolled back")
    assert canary_release(0.02, 0.02)[1] == "fully released"


def test_ab_statistics():
    z, p = two_proportion_z(500, 10000, 500, 10000)
    assert z == 0 and p == pytest.approx(1.0)
    assert sample_size_per_arm(0.05, 0.0025) > 3.5 * sample_size_per_arm(0.05, 0.005)


def test_team_draft_is_a_permutation_of_top_docs():
    rel, a, b = make_rankers()
    shown, team = team_draft_interleave(a, b, np.random.default_rng(0))
    assert len(shown) == len(set(shown)) == 10 and set(team.values()) <= {"A", "B"}
    assert set(shown) <= set(a[:10]) | set(b[:10])


def test_interleaving_more_sensitive_than_ab():
    rel, a, b = make_rankers()
    inter = sum(sessions_to_decide(rel, a, b, "interleave", 400, seed=s) for s in range(8))
    ab = sum(sessions_to_decide(rel, a, b, "ab", 400, seed=s) for s in range(8))
    assert inter > ab


def test_thompson_beats_even_split():
    ab, _ = route_traffic([0.05, 0.08], 8000, "ab")
    ts, share = route_traffic([0.05, 0.08], 8000, "thompson")
    assert ts > ab and share[1] > 0.7
