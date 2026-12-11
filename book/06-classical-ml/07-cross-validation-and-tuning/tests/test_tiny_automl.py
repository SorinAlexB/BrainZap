"""Tests for chapter 6.7's tiny AutoML."""
import numpy as np
import pytest

from cv_tuning_solutions import compare_equal_trials
from tiny_automl import FAMILIES, _decode, automl, build


@pytest.fixture(scope="module")
def linear_data():
    rng = np.random.default_rng(0)
    w = rng.normal(size=15)
    X = rng.normal(size=(300, 15))
    y = (X @ w + 0.5 * rng.normal(size=300) > 0).astype(int)
    return X, y


def test_cost_model_is_deterministic_and_monotone():
    _, c_small = _decode("rf", np.array([0.0, 0.0]))
    _, c_big = _decode("rf", np.array([1.0, 1.0]))
    assert c_small == pytest.approx(0.2) and c_big == pytest.approx(40.0)
    assert _decode("gb", np.array([1.0, 0.5, 1.0]))[1] == pytest.approx(16.0)
    assert _decode("logreg", np.array([0.3]))[1] == 1.0
    p, _ = _decode("knn", np.array([1.0, 0.9]))
    assert p == {"n_neighbors": 30, "weights": "distance"}


def test_every_family_builds_and_fits(linear_data):
    X, y = linear_data
    for fam in FAMILIES:
        params, _ = _decode(fam, np.array(FAMILIES[fam].start))
        assert 0.4 < build(fam, params).fit(X, y).score(X, y) <= 1.0


@pytest.mark.parametrize("strategy", ["random", "frugal"])
def test_budget_is_respected(linear_data, strategy):
    X, y = linear_data
    res = automl(X, y, budget=12, strategy=strategy, seed=1)
    assert res.spent <= 12 + 1e-9
    assert res.spent == pytest.approx(sum(t.cost for t in res.trials))
    capped = automl(X, y, budget=10 ** 6, strategy=strategy, seed=1, max_fits=5)
    assert len(capped.trials) == 5


def test_frugal_picks_the_clearly_best_family(linear_data):
    X, y = linear_data
    res = automl(X, y, budget=12, strategy="frugal", seed=0)
    assert res.best.family == "logreg"
    by_family = res.best_by_family()
    assert by_family["logreg"] + 0.03 < min(v for k, v in by_family.items() if k != "logreg")
    counts = res.counts()
    assert counts["logreg"] > max(v for k, v in counts.items() if k != "logreg")   # spent where it paid


def test_same_seed_same_trials_and_unknown_strategy(linear_data):
    X, y = linear_data
    a = automl(X, y, 6, "frugal", seed=3)
    b = automl(X, y, 6, "frugal", seed=3)
    assert [(t.family, t.params, t.error) for t in a.trials] == [(t.family, t.params, t.error) for t in b.trials]
    with pytest.raises(ValueError):
        automl(X, y, 6, "grid")


def test_leaderboard_sorted(linear_data):
    X, y = linear_data
    res = automl(X, y, 8, "random", seed=2)
    errs = [t.error for t in res.leaderboard(len(res.trials))]
    assert errs == sorted(errs) and res.best.error == errs[0]


def test_exercise_equal_trials(linear_data):
    X, y = linear_data
    out = compare_equal_trials(X, y, 4, seeds=[0, 1], families=("logreg", "knn"))
    assert set(out) == {"random", "frugal"} and all(0 <= v < 0.5 for v in out.values())
