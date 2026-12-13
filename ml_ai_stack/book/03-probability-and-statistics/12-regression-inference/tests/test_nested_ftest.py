import numpy as np
import statsmodels.api as sm
from statsmodels.stats.anova import anova_lm

from nested_ftest import nested_f_test, null_rejection_rates, poly_design, sequential_poly_tests


def _data(seed=0, n=150):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, 4))
    y = 1 + X[:, 0] - 0.5 * X[:, 1] + rng.normal(size=n)
    return np.column_stack([np.ones(n), X]), y


def test_matches_statsmodels_anova_lm():
    X, y = _data()
    small, big = X[:, :3], X
    F, df1, df2, p = nested_f_test(small, big, y)
    ref = anova_lm(sm.OLS(y, small).fit(), sm.OLS(y, big).fit())
    assert df1 == 2 and df2 == len(y) - 5
    assert np.isclose(F, ref["F"].iloc[1]) and np.isclose(p, ref["Pr(>F)"].iloc[1])
    cmp = sm.OLS(y, big).fit().compare_f_test(sm.OLS(y, small).fit())
    assert np.allclose([F, p, df1], cmp)


def test_one_extra_column_gives_t_squared():
    X, y = _data(1)
    F, df1, _, p = nested_f_test(X[:, :4], X, y)
    fit = sm.OLS(y, X).fit()
    assert df1 == 1
    assert np.isclose(F, fit.tvalues[4] ** 2)
    assert np.isclose(p, fit.pvalues[4])


def test_rejection_rate_under_null_is_nominal():
    mean_sig, rate = null_rejection_rates(n=200, p=40, reps=600, seed=1)
    assert abs(rate - 0.05) < 0.03          # 600 replicates: sd of the rate is about 0.009
    assert abs(mean_sig - 40 * 0.05) < 0.4  # about 2 false t-alarms per fit


def test_sequential_tests_stop_at_true_degree():
    rng = np.random.default_rng(3)
    x = rng.uniform(0, 10, 300)
    y = 1 + x - 0.3 * x ** 2 + rng.normal(0, 2, 300)
    res = sequential_poly_tests(x, y, 5)
    assert [d for d, _, p in res if p < 0.01] == [1, 2]


def test_invalid_models_raise():
    X, y = _data()
    for small, big in [(X, X[:, :3]), (X, X)]:
        try:
            nested_f_test(small, big, y)
        except ValueError:
            continue
        raise AssertionError("expected ValueError")


def test_hierarchy_full_fit_invariant_to_shift_reduced_is_not():
    rng = np.random.default_rng(11)
    x1, x2 = rng.normal(2, 1, 300), rng.normal(1, 1, 300)
    y = 1 + 2 * x1 + 1.5 * x2 + x1 * x2 + rng.normal(0, 1, 300)

    def fitted(cols):
        D = np.column_stack([np.ones(300)] + cols)
        return D @ np.linalg.lstsq(D, y, rcond=None)[0]

    full = [fitted([x1, x2 + s, x1 * (x2 + s)]) for s in (0.0, -1.0)]
    reduced = [fitted([x2 + s, x1 * (x2 + s)]) for s in (0.0, -1.0)]   # x1 main effect dropped
    assert np.allclose(full[0], full[1])
    assert not np.allclose(reduced[0], reduced[1], atol=1e-3)
