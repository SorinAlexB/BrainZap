import math

import numpy as np
import pytest
from scipy import integrate, stats

from distributions_scratch import (bernoulli_pmf, beta_pdf, binomial_by_bernoullis, binomial_cdf,
                                   binomial_pmf, box_muller, exponential_cdf, exponential_pdf,
                                   gamma_pdf, geometric_pmf, normal_cdf, normal_pdf,
                                   poisson_by_arrivals, poisson_cdf, poisson_pmf, total_variation,
                                   uniform_pdf)
from distributions_scratch_solutions import (beta_from_gammas, gamma_poisson_counts, geometric_tail,
                                             height_probs, sum_of_exponentials, typo_probs)


def test_discrete_pmfs_match_scipy():
    for k in range(0, 21):
        assert math.isclose(binomial_pmf(k, 20, 0.3), stats.binom.pmf(k, 20, 0.3), rel_tol=1e-10)
        assert math.isclose(binomial_cdf(k, 20, 0.3), stats.binom.cdf(k, 20, 0.3), rel_tol=1e-10)
        assert math.isclose(poisson_pmf(k, 4.0), stats.poisson.pmf(k, 4.0), rel_tol=1e-10)
        assert math.isclose(poisson_cdf(k, 4.0), stats.poisson.cdf(k, 4.0), rel_tol=1e-10)
    for k in range(1, 30):
        assert math.isclose(geometric_pmf(k, 0.3), stats.geom.pmf(k, 0.3), rel_tol=1e-10)
    assert bernoulli_pmf(1, 0.2) == 0.2 and bernoulli_pmf(0, 0.2) == 0.8 and bernoulli_pmf(2, 0.2) == 0
    assert binomial_pmf(-1, 5, 0.5) == 0 and geometric_pmf(0, 0.5) == 0 and poisson_pmf(-1, 1) == 0


def test_poisson_pmf_no_overflow():
    assert math.isclose(poisson_pmf(1000, 1000.0), stats.poisson.pmf(1000, 1000.0), rel_tol=1e-9)


def test_continuous_pdfs_match_scipy():
    xs = np.linspace(0.01, 5, 40)
    for x in xs:
        assert math.isclose(exponential_pdf(x, 2.0), stats.expon(scale=0.5).pdf(x), rel_tol=1e-10)
        assert math.isclose(exponential_cdf(x, 2.0), stats.expon(scale=0.5).cdf(x), rel_tol=1e-10)
        assert math.isclose(normal_pdf(x, 1, 3), stats.norm(1, 3).pdf(x), rel_tol=1e-10)
        assert math.isclose(normal_cdf(x, 1, 3), stats.norm(1, 3).cdf(x), rel_tol=1e-10)
        assert math.isclose(gamma_pdf(x, 3, 2.0), stats.gamma(a=3, scale=0.5).pdf(x), rel_tol=1e-10)
        assert math.isclose(uniform_pdf(x, 0, 5), stats.uniform(0, 5).pdf(x))
    for x in np.linspace(0.01, 0.99, 40):
        assert math.isclose(beta_pdf(x, 2, 5), stats.beta(2, 5).pdf(x), rel_tol=1e-10)
        assert math.isclose(beta_pdf(x, 0.5, 0.5), stats.beta(0.5, 0.5).pdf(x), rel_tol=1e-10)
    assert beta_pdf(0, 2, 2) == 0 and gamma_pdf(-1, 2, 1) == 0 and exponential_pdf(-1, 1) == 0


@pytest.mark.parametrize("pdf", [lambda x: beta_pdf(x, 2, 5), lambda x: gamma_pdf(x, 3, 2.0),
                                 lambda x: normal_pdf(x, 0, 2), lambda x: exponential_pdf(x, 0.5)])
def test_densities_integrate_to_one(pdf):
    total, _ = integrate.quad(pdf, -50, 200, limit=400, points=[0, 1])
    assert math.isclose(total, 1.0, rel_tol=1e-6)


def test_binomial_to_poisson_tv_shrinks():
    k = np.arange(60)
    poi = np.array([poisson_pmf(i, 4.0) for i in k])
    tvs = [total_variation(np.array([binomial_pmf(i, n, 4 / n) for i in k]), poi) for n in (10, 100, 1000)]
    assert tvs[0] > tvs[1] > tvs[2]
    assert all(tv <= 4 * 4 / n for tv, n in zip(tvs, (10, 100, 1000)))   # Le Cam: TV <= n p^2


def test_box_muller_is_standard_normal():
    z = box_muller(200_001, seed=1)
    assert z.size == 200_001
    assert stats.kstest(z, "norm").pvalue > 0.001
    assert abs(z.mean()) < 4 / math.sqrt(z.size)


def test_samplers_match_distributions():
    b = binomial_by_bernoullis(20, 0.3, 50_000, seed=2)
    assert abs(b.mean() - 6) < 4 * math.sqrt(4.2 / 50_000)
    p = poisson_by_arrivals(4.0, 20_000, seed=3)
    for k in range(10):
        pk = stats.poisson.pmf(k, 4.0)
        assert abs((p == k).mean() - pk) < 4 * math.sqrt(pk * (1 - pk) / 20_000)


def test_exponential_memoryless_simulation():
    w = np.random.default_rng(4).exponential(10.0, 1_000_000)
    surv = w[w > 20]
    p = (surv > 25).mean()
    assert abs(p - math.exp(-0.5)) < 4 * math.sqrt(0.24 / surv.size)


def test_exercise_1_typos():
    t = typo_probs()
    assert math.isclose(t["binom_0"], stats.binom.pmf(0, 2000, 0.001))
    assert math.isclose(t["poisson_0"], math.exp(-2))
    assert math.isclose(t["poisson_ge3"], stats.poisson.sf(2, 2))
    assert abs(t["binom_ge3"] - t["poisson_ge3"]) < 1e-3


def test_exercise_2_heights():
    tall, mid, (lo, hi) = height_probs()
    assert math.isclose(tall, stats.norm.sf(2))
    assert math.isclose(mid, 0.6826894921370859)
    assert math.isclose(lo, 170 - 19.599639845400542) and math.isclose(hi, 170 + 19.599639845400542)


def test_exercise_3_gamma_sum():
    s = sum_of_exponentials(3, 2.0, 50_000, seed=5)
    assert stats.kstest(s, stats.gamma(a=3, scale=0.5).cdf).pvalue > 0.001
    assert abs(s.mean() - 1.5) < 4 * math.sqrt(0.75 / 50_000)


def test_exercise_4_geometric_memoryless():
    p = 0.2
    tail = lambda n: 1 - sum(geometric_pmf(k, p) for k in range(1, n + 1))
    assert math.isclose(tail(8) / tail(5), tail(3))
    assert math.isclose(tail(3), geometric_tail(3, p))


def test_exercise_5_negative_binomial():
    x = gamma_poisson_counts(2.0, 0.5, 200_000, seed=6)
    assert abs(x.mean() - 4) < 4 * math.sqrt(12 / 200_000)
    assert abs(x.var() - 12) < 0.3
    nb = stats.nbinom(2, 0.5 / 1.5)
    for k in range(0, 15):
        pk = nb.pmf(k)
        assert abs((x == k).mean() - pk) < 4 * math.sqrt(pk * (1 - pk) / x.size) + 1e-4


def test_exercise_6_beta_from_gammas():
    for a, b in [(2, 5), (0.5, 0.5)]:
        s = beta_from_gammas(a, b, 50_000, seed=7)
        cdf = lambda t, a=a, b=b: np.array([integrate.quad(lambda u: beta_pdf(u, a, b), 0, ti)[0]
                                            for ti in np.atleast_1d(t)])
        grid = np.quantile(s, np.linspace(0.05, 0.95, 19))
        emp = np.searchsorted(np.sort(s), grid, side="right") / s.size
        assert np.max(np.abs(emp - cdf(grid))) < 0.01
        assert stats.kstest(s, stats.beta(a, b).cdf).pvalue > 0.001
