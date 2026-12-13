import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eda_extras import (frequency_table, kendall_tau, mean_abs_dev, median_abs_dev, modes,
                        permutation_null_of_r, to_ordered, trimmed_std, weighted_mean,
                        weighted_median, weighted_quantile)


def test_ordered_category_sorts_by_order_not_alphabet():
    s, unseen = to_ordered(pd.Series(["medium", "high", "low", "low"]), ["low", "medium", "high"])
    assert s.sort_values().tolist() == ["low", "low", "medium", "high"]
    assert sorted(["medium", "high", "low"]) == ["high", "low", "medium"]      # alphabetical differs
    assert s.max() == "high" and (s > "low").tolist() == [True, True, False, False]
    assert s.cat.codes.tolist() == [1, 2, 0, 0] and unseen == []


def test_unseen_level_becomes_nan_or_raises():
    s, unseen = to_ordered(pd.Series(["low", "urgent", "high"]), ["low", "medium", "high"])
    assert s.isna().tolist() == [False, True, False] and unseen == ["urgent"]
    with pytest.raises(TypeError):
        s.iloc[0] = "urgent"


def test_weighted_mean_matches_numpy_average():
    rng = np.random.default_rng(0)
    x, w = rng.normal(size=50), rng.uniform(0.1, 3, 50)
    assert np.isclose(weighted_mean(x, w), np.average(x, weights=w))


def test_weighted_median_unit_weights_equals_median():
    rng = np.random.default_rng(1)
    for n in (5, 7, 21):
        x = rng.normal(size=n)
        assert weighted_median(x, np.ones(n)) == np.median(x)
    x = rng.normal(size=10)
    assert np.isclose(weighted_median(x, np.ones(10)), np.median(x))


def test_integer_weights_equal_row_repetition():
    rng = np.random.default_rng(2)
    x = rng.normal(size=9)
    w = rng.integers(1, 5, 9)
    rep = np.repeat(x, w)
    assert np.isclose(weighted_median(x, w), np.median(rep))
    assert np.isclose(weighted_mean(x, w), rep.mean())
    assert weighted_quantile(x, w, 0.9) == np.quantile(rep, 0.9, method="inverted_cdf")


def test_weighted_median_moves_toward_heavy_value():
    assert weighted_median([1, 2, 10], [1, 1, 5]) == 10
    assert weighted_median([1, 2, 10], [1, 1, 1]) == 2


def test_spread_ratios_on_normal_draws():
    x = np.random.default_rng(0).normal(size=1_000_000)
    sd = x.std()
    assert abs(mean_abs_dev(x) / sd - 0.798) < 0.005
    assert abs(median_abs_dev(x) / sd - 0.674) < 0.005
    assert abs(median_abs_dev(x, scaled=True) / sd - 1.0) < 0.005
    assert mean_abs_dev(x) > median_abs_dev(x)


def test_trimmed_std_smaller_with_outliers():
    x = np.append(np.random.default_rng(0).normal(size=200), [50, -50])
    assert trimmed_std(x, 0.05) < 0.2 * x.std(ddof=1)


def test_cut_table_sums_to_n_and_keeps_empty_bins():
    x = [1, 2, 3, 9]
    t = frequency_table(x, [0, 3, 6, 9, 12])
    assert t["count"].sum() == 4 and t["count"].tolist() == [3, 0, 1, 0]


def test_qcut_bins_have_equal_counts():
    x = np.random.default_rng(0).lognormal(size=1000)
    t = frequency_table(x, 10, kind="count")
    assert t["count"].max() - t["count"].min() <= 1
    x2 = np.random.default_rng(1).lognormal(size=1003)
    t2 = frequency_table(x2, 10, kind="count")
    assert t2["count"].max() - t2["count"].min() <= 1


def test_modes_and_ties():
    assert modes([3, 1, 1, 2, 2, 5]) == [1, 2]
    assert modes(["a", "b", "b"]) == ["b"]


def test_kendall_matches_scipy_without_ties():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=60), rng.normal(size=60)
    y = y + 0.5 * x
    assert np.isclose(kendall_tau(x, y), stats.kendalltau(x, y).statistic)
    assert kendall_tau([1, 2, 3], [3, 2, 1]) == -1.0


def test_permutation_null_critical_value_at_n30():
    r = permutation_null_of_r(30, 20_000, seed=3)
    crit = np.quantile(np.abs(r), 0.95)
    t_crit = stats.t.ppf(0.975, 28)
    assert abs(crit - t_crit / np.sqrt(28 + t_crit ** 2)) < 0.03
    assert abs(t_crit / np.sqrt(28 + t_crit ** 2) - 0.361) < 0.001
