import numpy as np

from double_descent import double_descent_curve, min_norm_fit

R = double_descent_curve(n_sims=41, seed=3)
N = 20


def test_test_error_peaks_at_interpolation_threshold():
    assert abs(R["d"][np.argmax(R["test"])] - N) <= 3


def test_second_descent_below_the_peak_and_not_better_than_best_underparameterized():
    assert R["test"][199] < R["test"][N - 1] / 100
    assert R["test"][199] < R["test"][N - 1]
    assert R["test"][:N - 1].min() < R["test"][199] * 1.3     # tuned d < n is competitive


def test_weight_norm_peaks_near_n_and_shrinks_afterwards():
    assert abs(R["d"][np.argmax(R["norm"])] - N) <= 3
    assert R["norm"][199] < R["norm"][N - 1] / 1000


def test_train_error_zero_from_d_equals_n_and_positive_before():
    assert R["train"][N - 1] < 1e-8 and R["train"][N + 20] < 1e-8
    assert R["train"][4] > 1e-3


def test_min_norm_fit_equals_ols_when_overdetermined_and_has_smallest_norm_when_underdetermined():
    rng = np.random.default_rng(0)
    A, y = rng.normal(size=(30, 5)), rng.normal(size=30)
    assert np.allclose(min_norm_fit(A, y), np.linalg.lstsq(A, y, rcond=None)[0])
    B, z = rng.normal(size=(5, 12)), rng.normal(size=5)
    w = min_norm_fit(B, z)
    assert np.allclose(B @ w, z)
    null_dir = np.linalg.svd(B)[2][-1]            # a direction with B @ null_dir = 0
    assert np.linalg.norm(w + 0.5 * null_dir) > np.linalg.norm(w)


def test_ridge_on_all_features_beats_min_norm():
    assert R["ridge"][0.1] < R["test"][199]
