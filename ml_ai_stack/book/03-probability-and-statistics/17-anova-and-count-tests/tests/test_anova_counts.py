import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from scipy import stats
from sklearn.feature_selection import SelectKBest, chi2

from anova_counts import (anova_oneway, anova_twoway_balanced, chi2_statistic, digit_counts,
                          expected_counts, fisher_exact_2x2, hypergeom_table_prob, interior_digits,
                          pearson_residuals, perm_anova, perm_chi2)
from anova_counts_solutions import tukey_pairs


def three_groups(seed=0, shift=(0, 0.5, 1.0), n=(8, 10, 12)):
    rng = np.random.default_rng(seed)
    return [rng.normal(s, 1.0, k) for s, k in zip(shift, n)]


def test_oneway_matches_scipy_f_oneway():
    g = three_groups()
    t = anova_oneway(g)
    ref = stats.f_oneway(*g)
    assert np.isclose(t["F"], ref.statistic) and np.isclose(t["p"], ref.pvalue)


def test_oneway_table_matches_statsmodels():
    g = three_groups(1)
    df = pd.DataFrame({"y": np.concatenate(g), "g": np.repeat(list("abc"), [len(x) for x in g])})
    tab = sm.stats.anova_lm(smf.ols("y ~ C(g)", df).fit())
    t = anova_oneway(g)
    assert np.isclose(tab.loc["C(g)", "sum_sq"], t["ss_between"])
    assert np.isclose(tab.loc["Residual", "sum_sq"], t["ss_within"])
    assert tab.loc["C(g)", "df"] == t["df_between"] and tab.loc["Residual", "df"] == t["df_within"]
    assert np.isclose(tab.loc["C(g)", "F"], t["F"])


def test_sum_of_squares_identity():
    for seed in range(5):
        t = anova_oneway(three_groups(seed))
        assert abs(t["ss_total"] - t["ss_between"] - t["ss_within"]) < 1e-10


def test_permutation_p_close_to_f_p_on_normal_data():
    g = three_groups(2, shift=(0, 0.8, 1.2))
    _, p_perm = perm_anova(g, n_perm=4000, seed=0)
    assert abs(p_perm - anova_oneway(g)["p"]) < 0.02


def test_two_groups_F_is_t_squared():
    a, b = three_groups(3, shift=(0, 0.7), n=(15, 20))
    t = stats.ttest_ind(a, b, equal_var=True)
    assert np.isclose(anova_oneway([a, b])["F"], t.statistic ** 2)


def test_anova_equals_regression_f():
    g = three_groups(4)
    y = np.concatenate(g)
    D = pd.get_dummies(np.repeat(list("abc"), [len(x) for x in g]), drop_first=True).astype(float)
    fit = sm.OLS(y, sm.add_constant(D)).fit()
    assert np.isclose(fit.fvalue, anova_oneway(g)["F"])


def _two_way_data(seed, effect):
    rng = np.random.default_rng(seed)
    a = np.repeat(["a1", "a2", "a3"], 40)
    b = np.tile(np.repeat(["b1", "b2"], 20), 3)
    y = rng.normal(0, 1, 120) + (a == "a2") * 0.5 + (b == "b2") * 0.8
    y += effect * ((a == "a3") & (b == "b2"))
    return y, a, b


def test_twoway_matches_statsmodels_typ2():
    y, a, b = _two_way_data(0, 1.0)
    ours = anova_twoway_balanced(y, a, b)
    tab = sm.stats.anova_lm(smf.ols("y ~ C(a) * C(b)", pd.DataFrame({"y": y, "a": a, "b": b})).fit(), typ=2)
    for name, row in [("A", "C(a)"), ("B", "C(b)"), ("A:B", "C(a):C(b)")]:
        assert np.isclose(ours[name][0], tab.loc[row, "sum_sq"])
        assert np.isclose(ours[name][3], tab.loc[row, "F"])
        assert np.isclose(ours[name][4], tab.loc[row, "PR(>F)"])
    assert np.isclose(ours["Residual"][0], tab.loc["Residual", "sum_sq"])


def test_planted_interaction_is_detected_and_null_is_not():
    hit = np.mean([anova_twoway_balanced(*_two_way_data(s, 1.2))["A:B"][4] < 0.05 for s in range(100)])
    fp = np.mean([anova_twoway_balanced(*_two_way_data(s, 0.0))["A:B"][4] < 0.05 for s in range(100)])
    assert hit > 0.7 and fp < 0.12


def test_unbalanced_design_rejected():
    import pytest
    with pytest.raises(ValueError):
        anova_twoway_balanced([1, 2, 3, 4, 5], ["a", "a", "a", "b", "b"], ["x", "y", "x", "y", "x"])


def test_pearson_residuals_square_to_chi2():
    t = np.array([[30, 70], [45, 55], [60, 40]])
    ref = stats.chi2_contingency(t, correction=False)
    assert np.isclose((pearson_residuals(t) ** 2).sum(), ref.statistic)
    assert np.allclose(expected_counts(t), ref.expected_freq)
    assert np.isclose(chi2_statistic(t), ref.statistic)


def test_simulated_p_close_to_asymptotic_on_large_counts():
    t = np.array([[120, 180], [150, 150]])
    p_asym = stats.chi2_contingency(t, correction=False).pvalue
    assert abs(perm_chi2(t, 4000, seed=1)[1] - p_asym) < 0.02


def test_sparse_table_simulated_p_is_closer_to_fisher():
    t = np.array([[1, 9], [6, 4]])
    p_asym = stats.chi2_contingency(t, correction=False).pvalue
    p_sim = perm_chi2(t, 8000, seed=0)[1]
    p_fisher = stats.fisher_exact(t)[1]
    assert abs(p_sim - p_fisher) < abs(p_asym - p_fisher) and abs(p_sim - p_asym) > 0.02


def test_fisher_matches_scipy():
    for t in ([[7, 1], [2, 6]], [[3, 9], [10, 2]], [[1, 1], [0, 5]], [[20, 15], [10, 35]], [[0, 4], [4, 0]]):
        assert np.isclose(fisher_exact_2x2(t), stats.fisher_exact(t)[1], rtol=1e-9)


def test_table_probabilities_sum_to_one():
    r1, r2, c1 = 8, 7, 9
    total = sum(hypergeom_table_prob(a, r1 - a, c1 - a, r2 - (c1 - a)) for a in range(max(0, c1 - r2), min(r1, c1) + 1))
    assert np.isclose(total, 1.0)


def test_digit_screen_passes_uniform_and_flags_biased():
    rng = np.random.default_rng(0)
    honest = rng.integers(1000, 99999, 3000)
    fake = np.array([int("".join(str(d) for d in rng.choice(10, 4, p=[.02, .02, .15, .15, .15, .02, .15, .15, .15, .04])))
                     + 10000 for _ in range(3000)])
    p_ok = stats.chisquare(digit_counts(interior_digits(honest))).pvalue
    p_bad = stats.chisquare(digit_counts(interior_digits(fake))).pvalue
    assert p_ok > 0.01 and p_bad < 1e-6


def test_chi2_feature_filter_ranks_planted_feature_first():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 500)
    X = rng.poisson(3, (500, 6)).astype(float)
    X[:, 4] = rng.poisson(2 + 3 * y)
    sel = SelectKBest(chi2, k=1).fit(X, y)
    assert int(np.argmax(sel.scores_)) == 4 and sel.get_support()[4]


def test_tukey_solution_matches_scipy():
    g = three_groups(5, shift=(0, 0, 1.5), n=(15, 15, 15))
    ours = tukey_pairs(g)
    ref = stats.tukey_hsd(*g)
    assert np.isclose(ours[(0, 2)], ref.pvalue[0, 2], atol=1e-6)
    assert ours[(0, 2)] < 0.05 < ours[(0, 1)]


def test_solution_helpers():
    from anova_counts_solutions import anova_power, family_wise_error, fisher_from_counts, last_digit_pvalue
    assert abs(family_wise_error(4) - (1 - 0.95 ** 6)) < 1e-12 and abs(family_wise_error(2) - 0.05) < 1e-12
    assert abs(anova_power([0, 0, 0], 1.0, 20, reps=800) - 0.05) < 0.03
    assert anova_power([0, 0.5, 1.0], 1.0, 20, reps=300) > anova_power([0, 0.2, 0.4], 1.0, 20, reps=300)
    assert np.isclose(fisher_from_counts(7, 1, 2, 6), stats.fisher_exact([[7, 1], [2, 6]])[1])
    rng = np.random.default_rng(0)
    assert last_digit_pvalue(rng.integers(100, 10_000, 5000)) > 0.01
    assert last_digit_pvalue(rng.integers(10, 1000, 5000) * 5) < 1e-6
