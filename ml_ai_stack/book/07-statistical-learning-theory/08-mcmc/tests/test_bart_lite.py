import numpy as np

from bart_lite import bart_fit, leaf_ids, log_marginal, stump_test_mse


def make(seed=0):
    f = lambda x: np.sin(2 * np.pi * x) + 0.5 * x
    r = np.random.default_rng(seed)
    x = r.uniform(0, 1, 100)
    y = f(x) + 0.3 * r.standard_normal(100)
    xt = np.linspace(0, 1, 300)
    yt = f(xt) + 0.3 * np.random.default_rng(seed + 1).standard_normal(300)
    return x, y, xt, yt


def test_leaf_ids_partition():
    x = np.array([0.1, 0.4, 0.6, 0.9])
    assert leaf_ids(x, (None, None, None)).tolist() == [0, 0, 0, 0]
    assert leaf_ids(x, (0.5, 0.2, None)).tolist() == [1, 2, 3, 3]
    assert leaf_ids(x, (0.5, None, 0.8)).tolist() == [1, 1, 3, 4]


def test_marginal_prefers_the_true_split():
    x = np.linspace(0, 1, 100)
    resid = np.where(x <= 0.5, -1.0, 1.0)
    good = log_marginal(resid, leaf_ids(x, (0.5, None, None)), 0.1, 0.25)
    bad = log_marginal(resid, leaf_ids(x, (0.2, None, None)), 0.1, 0.25)
    none = log_marginal(resid, leaf_ids(x, (None, None, None)), 0.1, 0.25)
    assert good > bad and good > none


def test_posterior_mean_beats_stump_and_no_late_overfit():
    x, y, xt, yt = make()
    _, te, _ = bart_fit(x, y, xt, n_iter=500, seed=0)
    mse = lambda p: np.mean((yt - p) ** 2)
    assert mse(te[100:].mean(axis=0)) < 0.7 * stump_test_mse(x, y, xt, yt)
    early = mse(te[100:250].mean(axis=0))
    late = mse(te[100:].mean(axis=0))
    assert late < early * 1.05                       # more iterations do not raise the error


def test_reproducible_with_seed():
    x, y, xt, _ = make()
    a = bart_fit(x, y, xt, n_iter=40, seed=3)[1]
    b = bart_fit(x, y, xt, n_iter=40, seed=3)[1]
    c = bart_fit(x, y, xt, n_iter=40, seed=4)[1]
    assert np.array_equal(a, b) and not np.array_equal(a, c)
