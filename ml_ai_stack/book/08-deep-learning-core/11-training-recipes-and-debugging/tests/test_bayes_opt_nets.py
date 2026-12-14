import numpy as np
import pytest
from scipy.stats import norm
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import ConstantKernel, RBF

from bayes_opt_nets import (MedianPruner, SPACE, decode, expected_improvement, gp_posterior, rbf, run_search,
                            train_trial)


def test_gp_posterior_matches_sklearn_with_fixed_kernel():
    rng = np.random.default_rng(0)
    X, Xs = rng.random((12, 3)), rng.random((30, 3))
    y = np.sin(3 * X[:, 0]) + X[:, 1]
    mu, sd = gp_posterior(X, y, Xs, ell=0.3, sf2=1.0, noise=1e-4)
    gp = GaussianProcessRegressor(ConstantKernel(1.0, "fixed") * RBF(0.3, "fixed"), alpha=1e-4, optimizer=None)
    gp.fit(X, y)
    m2, s2 = gp.predict(Xs, return_std=True)
    assert np.allclose(mu, m2, atol=1e-6) and np.allclose(sd, s2, atol=1e-6)


def test_expected_improvement_matches_monte_carlo():
    rng = np.random.default_rng(1)
    for mu, sd, best in [(0.3, 0.5, 0.5), (1.0, 0.2, 0.4), (-1.0, 1.0, 0.0)]:
        f = rng.normal(mu, sd, size=2_000_000)
        mc = np.maximum(f - best, 0).mean()
        assert expected_improvement(np.array([mu]), np.array([sd]), best)[0] == pytest.approx(mc, rel=0.01, abs=1e-3)
    assert expected_improvement(np.array([0.2]), np.array([0.0]), 0.5)[0] == 0.0     # no uncertainty, no gain
    assert expected_improvement(np.array([0.9]), np.array([0.0]), 0.5)[0] == pytest.approx(0.4)


def test_ei_is_increasing_in_sigma_and_mu():
    s = np.linspace(0.05, 2, 20)
    assert np.all(np.diff(expected_improvement(np.zeros(20), s, 0.3)) > 0)
    m = np.linspace(-1, 1, 20)
    assert np.all(np.diff(expected_improvement(m, np.full(20, 0.5), 0.3)) > 0)


def test_decode_respects_bounds_and_scales():
    lo, hi = decode(np.zeros(3)), decode(np.ones(3))
    for name, (a, b, _) in SPACE.items():
        assert lo[name] == pytest.approx(a) and hi[name] == pytest.approx(b)
    mid = decode(np.full(3, 0.5))
    assert mid["lr"] == pytest.approx(np.sqrt(1e-4 * 0.3))            # log scale: geometric midpoint
    assert mid["dropout"] == pytest.approx(0.3) and isinstance(mid["width"], int)


def test_pruner_stops_a_scripted_bad_trial_and_keeps_a_good_one():
    p = MedianPruner(n_startup=3, warmup=2)
    for k in range(3):
        p.finish({1: 0.5 + 0.01 * k, 2: 0.7 + 0.01 * k, 3: 0.8 + 0.01 * k})
    assert not p.should_prune(1, 0.0)                                  # before warmup
    assert p.should_prune(2, 0.5)                                      # far below the median 0.71
    assert not p.should_prune(2, 0.71) and not p.should_prune(3, 0.9)
    assert not MedianPruner(n_startup=3).should_prune(5, 0.0)          # not enough finished trials


def test_pruned_trial_stops_early_and_unpruned_runs_full():
    p = MedianPruner(n_startup=2, warmup=5)
    p.finish({e: 0.99 for e in range(5, 31, 5)})
    p.finish({e: 0.99 for e in range(5, 31, 5)})
    bad = {"lr": 1e-4, "width": 8, "dropout": 0.6}
    value, hist, ran = train_trial(bad, pruner=p)
    assert ran == 5 and list(hist) == [5]
    value, hist, ran = train_trial({"lr": 3e-3, "width": 32, "dropout": 0.0})
    assert ran == 30 and len(hist) == 6 and value > 0.9


def test_search_is_reproducible_and_bayes_beats_a_constant_objective_loop():
    obj = lambda p, s, pr: (-(np.log10(p["lr"]) + 2) ** 2 - ((p["width"] - 64) / 100) ** 2, {}, 1)
    a = run_search("bayes", 20, seed=0, objective=obj)
    b = run_search("bayes", 20, seed=0, objective=obj)
    assert a.values == b.values
    r = np.mean([run_search("random", 20, seed=s, objective=obj).best_so_far()[-1] for s in range(5)])
    bo = np.mean([run_search("bayes", 20, seed=s, objective=obj).best_so_far()[-1] for s in range(5)])
    assert bo >= r - 1e-3
