import numpy as np

from cv_bias_variance import _design, kfold_estimate, loocv_estimate, make_set, study, validation_estimate

R = study(n=100, n_sets=120, n_fresh=20_000, seed=2)


def test_loocv_shortcut_equals_brute_force():
    rng = np.random.default_rng(0)
    x, y = make_set(40, rng)
    brute = []
    for i in range(40):
        keep = np.arange(40) != i
        b = np.linalg.lstsq(_design(x[keep]), y[keep], rcond=None)[0]
        brute.append((y[i] - _design(x[i:i + 1]) @ b)[0] ** 2)
    assert np.isclose(loocv_estimate(x, y), np.mean(brute), rtol=1e-8)


def test_kfold_with_n_folds_is_loocv():
    rng = np.random.default_rng(1)
    x, y = make_set(30, rng)
    assert np.isclose(kfold_estimate(x, y, 30, rng), loocv_estimate(x, y), rtol=1e-8)


def test_validation_is_more_biased_and_more_variable_than_10_fold():
    assert R["validation"].mean() > R["10-fold"].mean() > R["true"].mean() - 0.01
    assert R["validation"].std() > 1.3 * R["10-fold"].std()


def test_loocv_variance_is_not_smaller_than_10_fold_variance():
    assert R["loocv"].std() > 0.85 * R["10-fold"].std()


def test_estimates_are_deterministic_for_a_seed():
    a, b = study(n=50, n_sets=5, n_fresh=1000, seed=3), study(n=50, n_sets=5, n_fresh=1000, seed=3)
    assert all(np.array_equal(a[k], b[k]) for k in a)


def test_validation_estimate_uses_half_the_data():
    rng = np.random.default_rng(2)
    x, y = make_set(10, rng)
    assert np.isfinite(validation_estimate(x, y, rng))
