import numpy as np

from knn_vs_linear import compare, draw, true_function


def test_linear_truth_ols_beats_every_k():
    rng = np.random.default_rng(0)
    from knn_vs_linear import knn_test_mse_by_k, ols_test_mse
    wins = 0
    for _ in range(6):
        X_tr, y_tr = draw(100, 0, 0.0, 0.5, rng)
        X_te, y_te = draw(3000, 0, 0.0, 0.5, rng)
        wins += ols_test_mse(X_tr, y_tr, X_te, y_te) < knn_test_mse_by_k(X_tr, y_tr, X_te, y_te, (1, 3, 5, 10, 20, 40)).min()
    assert wins >= 5          # OLS beats the best kNN in (almost) every replicate


def test_strong_curve_makes_best_knn_beat_ols():
    ols, knn, _ = compare(0, 1.5, n_reps=3, n_test=2000, seed=1)
    assert knn < ols * 0.8


def test_knn_to_ols_ratio_rises_with_noise_features():
    ratios = []
    for n_noise in (0, 3, 10):
        ols, knn, _ = compare(n_noise, 1.5, n_reps=3, n_test=1500, seed=2, ks=(3, 8, 20))
        ratios.append(knn / ols)
    assert ratios[0] < ratios[1] < ratios[2]
    assert ratios[1] > 0.9 and ratios[2] > 1.0       # OLS is as good or better once p reaches about 4


def test_true_function_is_linear_when_curve_is_zero_and_keeps_its_mean():
    x = np.linspace(-1, 1, 5)
    assert np.allclose(true_function(x, 0.0), 1 + 2 * x)
    xs = np.linspace(-1, 1, 200001)
    assert abs(true_function(xs, 5.0).mean() - 1.0) < 1e-3
