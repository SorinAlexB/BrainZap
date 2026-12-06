import numpy as np
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score

from credit_separation import gini, ks_statistic


def _scores(seed=0, n=3000, shift=1.0):
    r = np.random.default_rng(seed)
    y = (r.random(n) < 0.1).astype(int)
    return y, r.normal(size=n) + shift * y


def test_gini_is_two_auc_minus_one():
    y, s = _scores()
    assert np.isclose(gini(y, s), 2 * roc_auc_score(y, s) - 1)


def test_ks_matches_scipy_two_sample_statistic():
    y, s = _scores(1)
    assert np.isclose(ks_statistic(y, s)[0], ks_2samp(s[y == 1], s[y == 0]).statistic)


def test_perfect_random_and_reversed_rankings():
    y = np.array([0, 0, 0, 1, 1, 1])
    assert gini(y, np.array([1, 2, 3, 4, 5, 6])) == 1.0 and ks_statistic(y, np.array([1, 2, 3, 4, 5, 6]))[0] == 1.0
    assert gini(y, np.array([6, 5, 4, 3, 2, 1])) == -1.0
    r = np.random.default_rng(0); yy = r.integers(0, 2, 4000); ss = r.random(4000)
    assert abs(gini(yy, ss)) < 0.06 and ks_statistic(yy, ss)[0] < 0.06


def test_ks_threshold_lies_between_class_centres_and_ties_are_handled():
    y, s = _scores(2, shift=2.0)
    ks, at = ks_statistic(y, s)
    assert s[y == 0].mean() < at < s[y == 1].mean() and 0 < ks < 1
    assert ks_statistic(np.array([0, 1, 0, 1]), np.array([1.0, 1.0, 1.0, 1.0]))[0] == 0.0


def test_gini_and_ks_rise_with_separation():
    g = [gini(*_scores(3, shift=d)) for d in (0.0, 0.5, 1.0, 2.0)]
    k = [ks_statistic(*_scores(3, shift=d))[0] for d in (0.0, 0.5, 1.0, 2.0)]
    assert g == sorted(g) and k == sorted(k)
