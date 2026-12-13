import numpy as np

from matrix_completion import choose_rank, iterative_svd_impute, low_rank_approx, mean_impute


def low_rank_data(seed=0, n=50, p=6, rank=2, noise=0.4, n_missing=30):
    r = np.random.default_rng(seed)
    X = r.standard_normal((n, rank)) @ r.standard_normal((rank, p)) + noise * r.standard_normal((n, p))
    X = (X - X.mean(axis=0)) / X.std(axis=0)
    observed = np.ones(X.shape, bool)
    observed.flat[r.choice(X.size, n_missing, replace=False)] = False
    return X, observed


def test_objective_non_increasing_and_observed_untouched():
    X, observed = low_rank_data()
    Xo = np.where(observed, X, np.nan)
    filled, history = iterative_svd_impute(Xo, observed, 2)
    assert np.all(np.diff(history) <= 1e-12)
    assert np.array_equal(filled[observed], X[observed])
    assert not np.isnan(filled).any()


def test_beats_mean_imputation_on_low_rank_data():
    wins = 0
    for seed in range(5):
        X, observed = low_rank_data(seed)
        Xo = np.where(observed, X, np.nan)
        filled, _ = iterative_svd_impute(Xo, observed, 2)
        err = lambda A: np.sqrt(np.mean((A[~observed] - X[~observed]) ** 2))
        wins += err(filled) < err(mean_impute(Xo, observed))
    assert wins == 5


def test_nothing_missing_is_the_truncated_svd():
    X, _ = low_rank_data()
    filled, _ = iterative_svd_impute(X, np.ones(X.shape, bool), 2)
    assert np.allclose(filled, X)                      # observed cells are kept, nothing to fill
    U, s, Vt = np.linalg.svd(X, full_matrices=False)
    assert np.allclose(low_rank_approx(X, 2), (U[:, :2] * s[:2]) @ Vt[:2])


def test_holdout_picks_true_rank():
    X, observed = low_rank_data(0)
    Xo = np.where(observed, X, np.nan)
    scores = choose_rank(Xo, observed, [1, 2, 3, 4], 30, 10, np.random.default_rng(100))
    assert min(scores, key=scores.get) == 2
