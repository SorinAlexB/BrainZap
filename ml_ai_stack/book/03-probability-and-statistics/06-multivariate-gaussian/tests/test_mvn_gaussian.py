import math

import numpy as np
import pytest
from scipy import stats
from sklearn.datasets import load_iris

from mvn_gaussian import (cholesky, conditional, ellipse_axes, linear_transform, mahalanobis,
                          marginal, mvn_logpdf, mvn_pdf, sample_mvn, solve_lower)
from mvn_gaussian_solutions import (MU, SIGMA, cholesky_by_hand, fraction_within, radius_95,
                                    random_sign_pair, regression_vs_conditional, weight_over_90,
                                    whiten)

SIG3 = np.array([[2.0, 0.6, -0.4], [0.6, 1.0, 0.3], [-0.4, 0.3, 1.5]])
MU3 = np.array([1.0, -2.0, 0.5])


def random_spd(d, seed):
    A = np.random.default_rng(seed).normal(size=(d, d))
    return A @ A.T + d * np.eye(d)


@pytest.mark.parametrize("d", [1, 2, 5, 12])
def test_cholesky_matches_numpy(d):
    S = random_spd(d, d)
    assert np.allclose(cholesky(S), np.linalg.cholesky(S))


def test_cholesky_rejects_bad_matrices():
    with pytest.raises(ValueError):
        cholesky(np.array([[1.0, 2.0], [2.0, 1.0]]))
    with pytest.raises(ValueError):
        cholesky(np.array([[1.0, 0.5], [0.0, 1.0]]))


def test_solve_lower_matches_scipy():
    from scipy.linalg import solve_triangular
    L = np.linalg.cholesky(random_spd(6, 0))
    b = np.random.default_rng(1).normal(size=(6, 3))
    assert np.allclose(solve_lower(L, b), solve_triangular(L, b, lower=True))


def test_logpdf_and_mahalanobis_match_scipy():
    ref = stats.multivariate_normal(MU3, SIG3)
    pts = np.random.default_rng(2).normal(size=(20, 3))
    assert np.allclose(mvn_logpdf(pts, MU3, SIG3), ref.logpdf(pts))
    assert np.allclose(mvn_pdf(pts, MU3, SIG3), ref.pdf(pts))
    from scipy.spatial.distance import mahalanobis as sp_maha
    VI = np.linalg.inv(SIG3)
    assert math.isclose(mahalanobis(pts[0], MU3, SIG3), sp_maha(pts[0], MU3, VI))


def test_sampler_moments_and_numpy_equivalence():
    X = sample_mvn(MU3, SIG3, 200_000, seed=3)
    assert np.allclose(X.mean(axis=0), MU3, atol=0.02)
    assert np.allclose(np.cov(X, rowvar=False), SIG3, atol=0.03)
    Y = np.random.default_rng(3).multivariate_normal(MU3, SIG3, size=200_000, method="cholesky")
    assert np.allclose(X, Y)


def test_chi_square_fraction_inside_ellipse():
    X = sample_mvn(MU3, SIG3, 100_000, seed=4)
    m2 = mahalanobis(X, MU3, SIG3) ** 2
    for c in [1, 2, 3]:
        p = stats.chi2.cdf(c * c, 3)
        assert abs(np.mean(m2 <= c * c) - p) < 4 * math.sqrt(p * (1 - p) / X.shape[0])


def test_marginal_conditional_linear():
    m, S = marginal(MU3, SIG3, [0, 2])
    assert np.allclose(m, [1.0, 0.5]) and np.allclose(S, [[2.0, -0.4], [-0.4, 1.5]])
    cm, cc = conditional(MU, SIGMA, [1], [0], np.array([190.0]))
    assert math.isclose(cm[0], 84.4) and math.isclose(cc[0, 0], 92.16)
    # conditional sd of the last coordinate equals the last Cholesky diagonal
    _, c3 = conditional(MU3, SIG3, [2], [0, 1], MU3[:2])
    assert math.isclose(math.sqrt(c3[0, 0]), cholesky(SIG3)[2, 2])
    A = np.array([[1.0, -1.0, 0.0]])
    lm, lc = linear_transform(MU3, SIG3, A, np.array([2.0]))
    assert np.allclose(lm, [5.0]) and np.allclose(lc, [[2.0 + 1.0 - 1.2]])


def test_ellipse_axes():
    lengths, vecs = ellipse_axes(SIGMA)
    assert np.allclose(lengths ** 2, np.linalg.eigvalsh(SIGMA))
    assert np.allclose(vecs @ np.diag(lengths ** 2) @ vecs.T, SIGMA)


def test_exercise_1_by_hand():
    L = cholesky_by_hand()
    assert np.allclose(L, cholesky(np.array([[4.0, 2.0], [2.0, 3.0]])))
    assert math.isclose(np.prod(np.diag(L)) ** 2, 8.0)


def test_exercise_2_weight():
    marg, cond = weight_over_90()
    assert math.isclose(marg, stats.norm.sf(20 / 12))
    assert math.isclose(cond, stats.norm.sf(5.6 / 9.6))
    assert cond > marg


def test_exercise_3_radius():
    assert math.isclose(radius_95(1), 1.959963984540054)
    assert radius_95(2) < radius_95(3) < radius_95(10)
    frac = fraction_within(MU3, SIG3, radius_95(3), 100_000, seed=5)
    assert abs(frac - 0.95) < 4 * math.sqrt(0.95 * 0.05 / 100_000)


def test_exercise_4_random_sign():
    x, y = random_sign_pair(200_000, seed=6)
    assert stats.kstest(y, "norm").pvalue > 0.001
    assert abs(np.corrcoef(x, y)[0, 1]) < 4 / math.sqrt(200_000)
    assert abs(np.mean(x + y == 0) - 0.5) < 4 * math.sqrt(0.25 / 200_000)
    assert np.allclose(np.abs(x), np.abs(y))


def test_exercise_5_regression():
    (K, b0, v), (Kf, b0f, vf) = regression_vs_conditional(MU3, SIG3, 200_000, seed=7)
    assert np.allclose(K, Kf, atol=0.01)
    assert abs(b0 - b0f) < 0.02
    assert abs(v - vf) < 0.02


def test_exercise_6_whiten():
    X = load_iris().data
    W = whiten(X)
    assert np.allclose(W.mean(axis=0), 0, atol=1e-12)
    assert np.allclose(np.cov(W, rowvar=False), np.eye(4))
    S = np.cov(X, rowvar=False)
    assert np.allclose((W ** 2).sum(axis=1), mahalanobis(X, X.mean(axis=0), S) ** 2)


def test_product_of_gaussians_identity_pointwise_and_normalization():
    from scipy import stats as st
    from mvn_gaussian import gaussian_product
    r = np.random.default_rng(0)
    for d in (1, 2, 3):
        a, b = r.normal(size=d), r.normal(size=d)
        M1, M2 = r.normal(size=(d, d)), r.normal(size=(d, d))
        A, B = M1 @ M1.T + np.eye(d), M2 @ M2.T + np.eye(d)
        c, C = gaussian_product(a, A, b, B)
        pts = r.normal(size=(10, d)) * 2
        lhs = st.multivariate_normal(a, A).pdf(pts) * st.multivariate_normal(b, B).pdf(pts)
        rhs = st.multivariate_normal(b, A + B).pdf(a) * st.multivariate_normal(c, C).pdf(pts)
        assert np.allclose(lhs, rhs)
        assert np.allclose(np.linalg.inv(C), np.linalg.inv(A) + np.linalg.inv(B))


def test_product_of_gaussians_monte_carlo_normalization_and_fusion_shrinks_variance():
    from scipy import stats as st
    from mvn_gaussian import gaussian_product
    r = np.random.default_rng(1)
    x = r.normal(1.0, 2.0, size=1_000_000)                  # draws from N(1, 4)
    est = np.mean(st.norm(3.0, 1.0).pdf(x))                  # E_{N(1,4)}[N(x | 3, 1)] = N(1 | 3, 5)
    assert est == pytest.approx(st.norm(3.0, np.sqrt(5.0)).pdf(1.0), rel=0.01)
    c, C = gaussian_product([1.0], [[4.0]], [3.0], [[1.0]])
    assert c[0] == pytest.approx(2.6) and C[0, 0] == pytest.approx(0.8) and C[0, 0] < 1.0


def test_mixture_moments_match_sampling_and_mixture_is_not_gaussian():
    from scipy import stats as st
    from mvn_gaussian import mixture_moments, mixture_pdf
    w, m, v = [0.4, 0.6], [-2.0, 2.0], [1.0, 0.5]
    mean, var = mixture_moments(w, m, v)
    assert mean == pytest.approx(0.4) and var == pytest.approx(0.4 * 1 + 0.6 * 0.5 + 0.4 * 4 + 0.6 * 4 - 0.16)
    r = np.random.default_rng(2)
    z = r.random(800_000) < w[0]
    x = np.where(z, r.normal(m[0], 1.0, z.size), r.normal(m[1], np.sqrt(0.5), z.size))
    assert x.mean() == pytest.approx(mean, abs=0.01) and x.var() == pytest.approx(var, rel=0.01)
    assert st.kurtosis(x) < -0.5
    grid = np.linspace(-10, 10, 20001)
    assert np.trapezoid(mixture_pdf(grid, w, m, v), grid) == pytest.approx(1.0, abs=1e-6)
    assert mixture_pdf(mean, w, m, v) < mixture_pdf(-2.0, w, m, v)
    assert var > w[0] * v[0] + w[1] * v[1]


def test_inverting_a_tall_linear_map_gives_sigma_squared_AtA_inverse():
    from mvn_gaussian import invert_linear_map_gaussian
    r = np.random.default_rng(3)
    A = r.normal(size=(9, 3))
    x = r.normal(size=3)
    m, S = invert_linear_map_gaussian(A, A @ x, 0.3**2 * np.eye(9))
    assert np.allclose(m, x) and np.allclose(S, 0.09 * np.linalg.inv(A.T @ A))
    ys = A @ x + 0.3 * r.normal(size=(200_000, 9))
    est = ys @ np.linalg.pinv(A).T
    assert np.allclose(np.cov(est.T), S, atol=2e-3)
