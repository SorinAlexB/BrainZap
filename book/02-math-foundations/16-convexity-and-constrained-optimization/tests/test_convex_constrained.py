import numpy as np
import pytest
from scipy.optimize import minimize, nnls

from convex_constrained import (chord_violation, closest_point_on_hyperplane, entropy, is_psd,
                                max_entropy_with_mean, nnls_kkt_residuals,
                                projected_gradient_nnls)
from convex_constrained_solutions import (convexity_answers, fence, kkt_solve,
                                          max_quadratic_on_sphere, project_simplex)


def test_chord_violation_detects_nonconvex_and_accepts_convex():
    s = lambda r: r.uniform(-2, 2, size=2)
    assert chord_violation(lambda x: float(x @ x), s) <= 1e-12
    assert chord_violation(lambda x: float(x[0] * x[1]), s) > 0.1


def test_is_psd():
    assert is_psd(np.array([[2.0, 1.0], [1.0, 2.0]]))
    assert not is_psd(np.array([[0.0, 1.0], [1.0, 0.0]]))
    rng = np.random.default_rng(0)
    for _ in range(10):
        z = rng.normal(size=5)
        p = np.exp(z) / np.exp(z).sum()
        assert is_psd(np.diag(p) - np.outer(p, p))


def test_closest_point_matches_slsqp_and_sensitivity():
    rng = np.random.default_rng(1)
    a, c = rng.normal(size=4), 3.0
    x, lam = closest_point_on_hyperplane(a, c)
    assert a @ x == pytest.approx(c)
    assert np.allclose(2 * x + lam * a, 0)                 # stationarity
    res = minimize(lambda v: v @ v, np.zeros(4), method="SLSQP", tol=1e-12,
                   constraints=[{"type": "eq", "fun": lambda v: a @ v - c}])
    assert np.allclose(res.x, x, atol=1e-6)
    val = lambda cc: float(np.sum(closest_point_on_hyperplane(a, cc)[0] ** 2))
    assert (val(c + 1e-6) - val(c - 1e-6)) / 2e-6 == pytest.approx(-lam, rel=1e-6)


def test_max_entropy_is_softmax_and_beats_alternatives():
    faces = np.arange(1, 7)
    p, theta = max_entropy_with_mean(faces, 4.5)
    assert p.sum() == pytest.approx(1) and p @ faces == pytest.approx(4.5)
    e = np.exp(theta * faces)
    assert np.allclose(p, e / e.sum())
    rng = np.random.default_rng(2)
    for _ in range(200):                                  # other distributions with mean 4.5
        q = rng.dirichlet(np.ones(6))
        # move q to mean 4.5 by mixing with a point mass that fixes the mean
        lo, hi = (np.eye(6)[5], 6.0) if q @ faces < 4.5 else (np.eye(6)[0], 1.0)
        t = (4.5 - q @ faces) / (hi - q @ faces)
        r = (1 - t) * q + t * lo
        assert entropy(r) <= entropy(p) + 1e-12


def test_max_entropy_uniform_when_mean_is_centre():
    p, theta = max_entropy_with_mean(np.arange(1, 7), 3.5)
    assert np.allclose(p, 1 / 6) and abs(theta) < 1e-9
    with pytest.raises(ValueError):
        max_entropy_with_mean([1, 2, 3], 3.0)


def test_projected_gradient_nnls_matches_scipy_and_kkt():
    rng = np.random.default_rng(3)
    A, b = rng.normal(size=(25, 5)), rng.normal(size=25)
    x = projected_gradient_nnls(A, b, 20000)
    assert np.allclose(x, nnls(A, b)[0], atol=1e-7)
    assert all(v < 1e-8 for v in nnls_kkt_residuals(A, b, x).values())


def test_exercise1_convexity_answers_consistent_with_chord_test():
    A = np.array([[1.0, 2.0], [0.0, 1.0], [3.0, -1.0]])
    b = np.array([1.0, 0.0, 2.0])
    fns = {
        "a": (lambda x: float(np.exp(x[0]) + x[0] ** 2), 1),
        "b": (lambda x: float(np.log(x[0])), 1),
        "c": (lambda x: float(abs(x[0]) + max(0.0, x[0] - 1)), 1),
        "d": (lambda x: float(x[0] ** 3), 1),
        "e": (lambda x: float(np.sum(np.abs(A @ x - b))), 2),
        "f": (lambda x: float(x[0] * x[1]), 2),
    }
    ans = convexity_answers()
    for key, (f, d) in fns.items():
        sampler = (lambda r, d=d: r.uniform(0.1, 3, size=d)) if key == "b" else (lambda r, d=d: r.uniform(-3, 3, size=d))
        gap = chord_violation(f, sampler)
        assert (gap <= 1e-12) == ans[key], key


def test_exercise2_fence():
    x, y, lam = fence()
    assert (x, y) == (5.0, 5.0) and lam == 2.5
    best = lambda P: (P / 4) ** 2
    assert (best(20 + 1e-6) - best(20 - 1e-6)) / 2e-6 == pytest.approx(lam)


def test_exercise3_rayleigh():
    rng = np.random.default_rng(4)
    M = rng.normal(size=(4, 4))
    A = M + M.T
    x, val = max_quadratic_on_sphere(A)
    assert np.linalg.norm(x) == pytest.approx(1) and x @ A @ x == pytest.approx(val)
    for seed in range(5):
        x0 = np.random.default_rng(seed).normal(size=4)
        res = minimize(lambda v: -(v @ A @ v), x0, method="SLSQP", tol=1e-12,
                       constraints=[{"type": "eq", "fun": lambda v: v @ v - 1}])
        assert -res.fun <= val + 1e-8


@pytest.mark.parametrize("c", [4.0, 2.0, -2.0, 0.5, -1.0, 3.0])
def test_exercise4_kkt(c):
    x, y, mu1, mu2 = kkt_solve(c)
    g1, g2 = x + y - c, -x
    grad = np.array([2 * (x - 2), 2 * (y - 1)])
    assert np.allclose(grad + mu1 * np.array([1, 1]) + mu2 * np.array([-1, 0]), 0)
    assert g1 <= 1e-12 and g2 <= 1e-12 and mu1 >= 0 and mu2 >= 0
    assert abs(mu1 * g1) < 1e-12 and abs(mu2 * g2) < 1e-12
    res = minimize(lambda v: (v[0] - 2) ** 2 + (v[1] - 1) ** 2, np.zeros(2), method="SLSQP", tol=1e-12,
                   constraints=[{"type": "ineq", "fun": lambda v: c - v[0] - v[1]},
                                {"type": "ineq", "fun": lambda v: v[0]}])
    assert np.allclose(res.x, [x, y], atol=1e-6)


def test_exercise5_project_simplex():
    rng = np.random.default_rng(5)
    for _ in range(20):
        v = rng.normal(size=6) * 2
        x = project_simplex(v)
        assert x.min() >= 0 and x.sum() == pytest.approx(1)
        res = minimize(lambda z: 0.5 * np.sum((z - v) ** 2), np.full(6, 1 / 6), method="SLSQP",
                       bounds=[(0, None)] * 6, tol=1e-12,
                       constraints=[{"type": "eq", "fun": lambda z: z.sum() - 1}])
        assert np.allclose(x, res.x, atol=1e-6)
        tau = (v - x)[x > 0][0]                           # lam from any positive entry
        mu = x - v + tau
        assert np.all(mu >= -1e-12) and np.allclose(mu * x, 0)
    p = np.array([0.2, 0.3, 0.5])
    assert np.allclose(project_simplex(p), p)
