import numpy as np
import pytest
from scipy import stats

from bayesian_inference import (beta_binomial_update, beta_summary, equal_tailed_interval, grid_mean,
                                grid_posterior, hpd_interval, posterior_predictive_next, prob_b_beats_a)
from bayesian_inference_solutions import (beta_hpd, gamma_poisson_update, normal_known_var_update,
                                          prob_b_beats_a_grid, rule_of_succession)

rng = np.random.default_rng(21)
GRID = np.linspace(1e-4, 1 - 1e-4, 4000)


def test_conjugate_update_matches_grid():
    for a, b, k, n in [(1, 1, 3, 10), (2, 8, 7, 20), (0.5, 0.5, 0, 5), (30, 10, 2, 40)]:
        post = grid_posterior(GRID, lambda p: stats.beta.logpdf(p, a, b),
                              lambda p: stats.binom.logpmf(k, n, p))
        a1, b1 = beta_binomial_update(a, b, k, n)
        assert grid_mean(GRID, post) == pytest.approx(a1 / (a1 + b1), abs=2e-3)
        assert post.sum() == pytest.approx(1.0)


def test_sequential_equals_batch_and_bad_input():
    data = rng.random(50) < 0.3
    a, b = 2.0, 3.0
    for d in data:
        a, b = beta_binomial_update(a, b, int(d), 1)
    assert (a, b) == beta_binomial_update(2.0, 3.0, int(data.sum()), 50)
    with pytest.raises(ValueError):
        beta_binomial_update(1, 1, 5, 3)


def test_beta_summary_matches_scipy():
    s = beta_summary(9, 21, 0.9)
    assert s["mean"] == pytest.approx(stats.beta.mean(9, 21))
    assert s["sd"] == pytest.approx(stats.beta.std(9, 21))
    assert s["interval"] == pytest.approx(stats.beta.interval(0.9, 9, 21))
    assert s["mode"] == pytest.approx(8 / 28)
    assert beta_summary(1, 3)["mode"] is None


def test_posterior_mean_is_weighted_average_and_predictive():
    a, b, k, n = 2, 8, 7, 20
    a1, b1 = beta_binomial_update(a, b, k, n)
    w = (a + b) / (a + b + n)
    assert a1 / (a1 + b1) == pytest.approx(w * a / (a + b) + (1 - w) * k / n)
    assert posterior_predictive_next(a1, b1) == pytest.approx(stats.betabinom(1, a1, b1).pmf(1))


def test_equal_tailed_grid_interval_close_to_exact():
    post = grid_posterior(GRID, lambda p: np.zeros_like(p), lambda p: stats.binom.logpmf(12, 40, p))
    assert equal_tailed_interval(GRID, post) == pytest.approx(stats.beta.interval(0.95, 13, 29), abs=1e-3)


def test_hpd_interval_is_narrowest_and_holds_level():
    s = rng.beta(2, 20, size=100_000)
    lo, hi = hpd_interval(s)
    assert np.mean((s >= lo) & (s <= hi)) == pytest.approx(0.95, abs=1e-3)
    eq_lo, eq_hi = np.quantile(s, [0.025, 0.975])
    assert hi - lo < eq_hi - eq_lo
    sym = rng.normal(size=100_000)
    assert hpd_interval(sym) == pytest.approx((-1.96, 1.96), abs=0.03)


def test_prob_b_beats_a_monte_carlo_vs_grid():
    pa, pb = (121, 881), (146, 856)
    assert prob_b_beats_a(pa, pb) == pytest.approx(prob_b_beats_a_grid(pa, pb), abs=3e-3)
    assert prob_b_beats_a_grid((50, 50), (50, 50)) == pytest.approx(0.5, abs=1e-6)


def test_rule_of_succession_and_gamma_poisson():
    assert rule_of_succession(3, 3) == pytest.approx(0.8)
    assert rule_of_succession(0, 0) == 0.5
    counts = rng.poisson(3.0, size=25)
    alpha, beta = gamma_poisson_update(2.0, 1.0, counts)
    grid = np.linspace(0.01, 10, 5000)
    post = grid_posterior(grid, lambda l: stats.gamma.logpdf(l, 2.0, scale=1.0),
                          lambda l: stats.poisson.logpmf(counts[:, None], l).sum(axis=0))
    assert grid_mean(grid, post) == pytest.approx(alpha / beta, abs=1e-3)


def test_normal_known_variance_update_vs_grid():
    x = rng.normal(4, 2, size=9)
    mean, var = normal_known_var_update(x, 4.0, 0.0, 1.0)
    grid = np.linspace(-5, 10, 6000)
    post = grid_posterior(grid, lambda m: stats.norm.logpdf(m, 0, 1),
                          lambda m: stats.norm.logpdf(x[:, None], m, 2).sum(axis=0))
    assert grid_mean(grid, post) == pytest.approx(mean, abs=1e-3)
    assert np.sum(post * (grid - mean) ** 2) == pytest.approx(var, rel=1e-2)


def test_beta_hpd():
    lo, hi = beta_hpd(2, 20)
    assert stats.beta.cdf(hi, 2, 20) - stats.beta.cdf(lo, 2, 20) == pytest.approx(0.95, abs=1e-6)
    assert stats.beta.pdf(lo, 2, 20) == pytest.approx(stats.beta.pdf(hi, 2, 20), rel=1e-3)
    eq = stats.beta.interval(0.95, 2, 20)
    assert hi - lo < eq[1] - eq[0]
    assert beta_hpd(5, 5) == pytest.approx(stats.beta.interval(0.95, 5, 5), abs=1e-4)


def test_bayes_factor_closed_form():
    from math import lgamma
    from bayesian_inference import bayes_factor, log_evidence_beta, log_evidence_fair
    k, n = 13, 20
    # B(1 + k, 1 + n - k) / B(1, 1) = k! (n - k)! / (n + 1)!
    exact = lgamma(k + 1) + lgamma(n - k + 1) - lgamma(n + 2)
    assert log_evidence_beta(1, 1, k, n) == pytest.approx(exact)
    assert bayes_factor(exact, log_evidence_fair(k, n)) == pytest.approx(0.6439, abs=1e-3)


def test_posterior_model_probs_sum_to_one_and_follow_prior():
    from bayesian_inference import posterior_model_probs
    p = posterior_model_probs([-3.0, -1.0, -800.0])
    assert p.sum() == pytest.approx(1.0) and p[1] > p[0] > p[2]
    q = posterior_model_probs([-2.0, -2.0], [0.9, 0.1])
    assert q == pytest.approx([0.9, 0.1])


def test_lindley_effect():
    from bayesian_inference import bayes_factor, log_evidence_fair, log_evidence_window
    n, k = 10000, 5100
    bfs = [bayes_factor(log_evidence_window(k, n, w), log_evidence_fair(k, n)) for w in (0.02, 0.1, 0.49)]
    assert bfs[0] > 1 > bfs[1] > bfs[2]
    assert 2 * stats.binom.sf(k - 1, n, 0.5) < 0.05


def test_window_evidence_matches_beta_for_full_range():
    from bayesian_inference import log_evidence_beta, log_evidence_window
    assert log_evidence_window(30, 50, 0.5 - 1e-9, num=400001) == pytest.approx(log_evidence_beta(1, 1, 30, 50), abs=1e-3)


def test_bic_error_does_not_grow_and_laplace_converges():
    from bayesian_inference import bic_log_evidence, laplace_log_evidence_bernoulli, log_evidence_beta
    errs = [log_evidence_beta(1, 1, int(0.6 * n), n) - bic_log_evidence(int(0.6 * n), n) for n in (100, 10000, 1000000)]
    assert max(abs(e) for e in errs) < 0.3 and abs(errs[2] - errs[1]) < 1e-3
    lap = [log_evidence_beta(1, 1, int(0.6 * n), n) - laplace_log_evidence_bernoulli(int(0.6 * n), n) for n in (10, 1000, 100000)]
    assert abs(lap[2]) < abs(lap[1]) < abs(lap[0]) < 0.1
