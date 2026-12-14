import numpy as np
import pytest
from scipy import stats
from statsmodels.stats.multitest import multipletests

from hypothesis_tests import benjamini_hochberg, bonferroni
from multiple_testing import (holm, permutation_null_stats, resampling_fdr, scheffe_contrast_test,
                              scheffe_critical, tukey_critical, two_sample_t_stats)


def test_holm_matches_statsmodels():
    rng = np.random.default_rng(0)
    for _ in range(30):
        p = np.where(rng.random(40) < 0.3, rng.uniform(0, 0.003, 40), rng.uniform(0, 1, 40))
        assert (holm(p, 0.05) == multipletests(p, alpha=0.05, method="holm")[0]).all()


def test_holm_rejects_superset_of_bonferroni():
    rng = np.random.default_rng(1)
    for _ in range(50):
        p = rng.uniform(0, 0.1, 30)
        assert (holm(p) | ~bonferroni(p)).all()
        assert holm(p).sum() >= bonferroni(p).sum()


def test_holm_edge_cases():
    assert holm([]).size == 0
    assert holm([0.2, 0.9]).sum() == 0
    assert holm([0.001, 0.002]).all()


def test_scheffe_critical_exceeds_tukey_for_pairs_and_plain_t():
    for k, n in [(3, 30), (4, 48), (6, 90)]:
        assert scheffe_critical(k, n) > tukey_critical(k, n) > stats.t.ppf(0.975, n - k)


def test_scheffe_contrast_pairwise_agrees_with_critical_value():
    rng = np.random.default_rng(2)
    groups = [rng.normal(0, 1, 12) for _ in range(4)]
    t, p = scheffe_contrast_test(groups, [1, -1, 0, 0])
    assert (abs(t) > scheffe_critical(4, 48)) == (p < 0.05)
    with pytest.raises(ValueError):
        scheffe_contrast_test(groups, [1, 1, 0, 0])


def _experiment(seed, df=None, shift=1.5, m=100, n=10, m_real=20, q=0.1, B=200):
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(2 * n, m)) if df is None else rng.standard_t(df, size=(2 * n, m))
    lab = np.arange(2 * n) < n
    real = np.arange(m) < m_real
    X[:n][:, real] += shift
    T = two_sample_t_stats(X, lab)
    c, rej, grid, fdr = resampling_fdr(T, permutation_null_stats(X, lab, B, seed), q)
    bh = benjamini_hochberg(2 * stats.t.sf(np.abs(T), 2 * n - 2), q)[0]
    return T, rej, bh, real, grid, fdr


def test_t_stats_match_scipy():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(14, 5))
    lab = np.arange(14) < 6
    ref = stats.ttest_ind(X[lab], X[~lab], equal_var=True).statistic
    assert np.allclose(two_sample_t_stats(X, lab), ref)


def test_fdr_hat_falls_with_the_threshold():
    T, rej, bh, real, grid, fdr = _experiment(0)
    # not monotone point by point (numerator and denominator both shrink), but falls overall
    coarse = [fdr[np.searchsorted(grid, c)] for c in (1.5, 2.5, 3.5, 4.5)]
    assert all(a > b for a, b in zip(coarse, coarse[1:]))
    assert stats.spearmanr(grid, fdr)[0] < -0.5


def test_resampling_set_close_to_bh_on_t_data_and_controls_fdp():
    runs = [_experiment(s, df=5, shift=2.0) for s in range(50)]
    n_res = np.mean([r[1].sum() for r in runs])
    n_bh = np.mean([r[2].sum() for r in runs])
    assert abs(n_res - n_bh) <= 0.2 * n_bh
    fdp = np.mean([(r[1] & ~r[3]).sum() / max(r[1].sum(), 1) for r in runs])
    assert fdp <= 0.1 + 0.05


def test_resampling_fdr_rejects_nothing_when_no_threshold_qualifies():
    rng = np.random.default_rng(4)
    X = rng.normal(size=(20, 30))
    lab = np.arange(20) < 10
    T = two_sample_t_stats(X, lab)
    c, rej, _, _ = resampling_fdr(T, permutation_null_stats(X, lab, 100, 4), q=0.001)
    assert c == float("inf") and not rej.any()
