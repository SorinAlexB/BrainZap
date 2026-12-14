import math

import numpy as np
import pandas as pd
import pytest
from scipy import stats

from eda_stats import (ANSCOMBE, describe, histogram, iqr, mad, mean, median, pearson, quantile, rank,
                       skewness, spearman, std, trimmed_mean, variance)
from eda_solutions import empirical_breakdown, kendall_tau, log_changes_pearson_not_spearman, simpson_reversal

rng = np.random.default_rng(0)
X = rng.lognormal(size=301).tolist()
Y = (np.array(X) * 2 + rng.normal(size=301)).tolist()


def test_location_and_spread_match_numpy():
    assert mean(X) == pytest.approx(np.mean(X))
    assert median(X) == pytest.approx(np.median(X))
    assert median([1, 2, 3, 4]) == 2.5
    for p in [0, 0.1, 0.25, 0.5, 0.9, 1]:
        assert quantile(X, p) == pytest.approx(np.quantile(X, p))
    assert variance(X) == pytest.approx(np.var(X, ddof=1))
    assert std(X, ddof=0) == pytest.approx(np.std(X))
    assert iqr(X) == pytest.approx(stats.iqr(X))
    assert mad(X) == pytest.approx(stats.median_abs_deviation(X))
    assert trimmed_mean(X, 0.1) == pytest.approx(stats.trim_mean(X, 0.1))


def test_skewness_matches_scipy_and_pandas():
    assert skewness(X) == pytest.approx(stats.skew(X))
    n = len(X)
    adjusted = skewness(X) * math.sqrt(n * (n - 1)) / (n - 2)
    assert adjusted == pytest.approx(pd.Series(X).skew())


def test_correlations_match_scipy():
    assert pearson(X, Y) == pytest.approx(stats.pearsonr(X, Y)[0])
    assert spearman(X, Y) == pytest.approx(stats.spearmanr(X, Y)[0])
    ties = [1, 2, 2, 3, 3, 3, 4]
    assert rank(ties) == pytest.approx(stats.rankdata(ties).tolist())
    assert spearman(ties, [7, 6, 5, 5, 4, 3, 1]) == pytest.approx(stats.spearmanr(ties, [7, 6, 5, 5, 4, 3, 1])[0])
    with pytest.raises(ValueError):
        pearson([1, 2], [1])


def test_histogram_matches_numpy():
    counts, edges = histogram(X, 12)
    ref_counts, ref_edges = np.histogram(X, bins=12)
    assert counts == ref_counts.tolist()
    assert edges == pytest.approx(ref_edges.tolist())
    assert sum(counts) == len(X)


def test_anscombe_summaries_agree():
    pairs = [("x123", "y1"), ("x123", "y2"), ("x123", "y3"), ("x4", "y4")]
    for xs, ys in pairs:
        x, y = ANSCOMBE[xs], ANSCOMBE[ys]
        assert mean(x) == pytest.approx(9.0)
        assert mean(y) == pytest.approx(7.50, abs=0.01)
        assert pearson(x, y) == pytest.approx(0.816, abs=0.001)
        slope = np.polyfit(x, y, 1)[0]
        assert slope == pytest.approx(0.500, abs=0.001)


def test_describe_and_edge_cases():
    d = describe([1.0, 2.0, 3.0])
    assert d["median"] == 2.0 and d["skew"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        mean([])
    with pytest.raises(ValueError):
        quantile([1, 2], 1.5)


def test_exercise1_values():
    data = [2, 4, 4, 5, 7, 9, 30]
    assert mean(data) == pytest.approx(61 / 7)
    assert (median(data), quantile(data, 0.25), quantile(data, 0.75), iqr(data), mad(data)) == (5, 4, 8, 4, 2)
    big = data[:-1] + [3000]
    assert (median(big), iqr(big), mad(big)) == (5, 4, 2)


def test_log_invariance():
    x = list(range(1, 30))
    y = [math.exp(v / 5) + 1 for v in x]
    r, rlog, rho, rholog = log_changes_pearson_not_spearman(x, y)
    assert rho == pytest.approx(rholog) == pytest.approx(1.0)
    assert r != pytest.approx(rlog)


def test_kendall_tau_matches_scipy():
    x = rng.normal(size=60).tolist()
    y = (np.array(x) + rng.normal(size=60)).tolist()
    assert kendall_tau(x, y) == pytest.approx(stats.kendalltau(x, y)[0])
    assert kendall_tau([1, 2, 3], [3, 2, 1]) == -1


def test_simpson_reversal():
    stones = pd.DataFrame({"treatment": ["A", "A", "B", "B"], "stratum": ["small", "large", "small", "large"],
                           "success": [81, 192, 234, 55], "patients": [87, 263, 270, 80]})
    assert simpson_reversal(stones)
    balanced = stones.assign(patients=[100, 100, 100, 100], success=[90, 70, 85, 65])
    assert not simpson_reversal(balanced)


def test_empirical_breakdown():
    assert empirical_breakdown(np.mean) == 0.01
    assert empirical_breakdown(lambda v: stats.trim_mean(v, 0.1)) == 0.11
    assert empirical_breakdown(np.median) == 0.50
