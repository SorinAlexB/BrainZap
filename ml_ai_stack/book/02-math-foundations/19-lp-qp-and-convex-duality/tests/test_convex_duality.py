import numpy as np
import pytest
from scipy.optimize import linprog

from convex_duality import (biconjugate_grid, conjugate_grid, lp_dual, lp_primal, minimax_gap, qp_dual,
                            qp_primal, ridge_dual, ridge_primal)
from convex_duality_solutions import (convex_envelope, has_saddle_point, project_halfspace, quartic_conjugate,
                                      small_lp_duality)

rng = np.random.default_rng(3)


def test_minimax_inequality_on_random_tables():
    for _ in range(200):
        low, high = minimax_gap(rng.normal(size=(5, 7)))
        assert low <= high + 1e-12


def random_feasible_lp(n=3, m=8, seed=0):
    r = np.random.default_rng(seed)
    A = r.normal(size=(m, n))
    x0 = r.normal(size=n)
    b = A @ x0 + r.uniform(0.2, 1.0, size=m)          # x0 is strictly feasible
    # bounded: add a box so the primal optimum exists
    A = np.vstack([A, np.eye(n), -np.eye(n)])
    b = np.concatenate([b, 10 * np.ones(2 * n)])
    return r.normal(size=n), A, b


@pytest.mark.parametrize("seed", range(5))
def test_lp_strong_duality_and_complementary_slackness(seed):
    c, A, b = random_feasible_lp(seed=seed)
    x, p = lp_primal(c, A, b)
    lam, d = lp_dual(c, A, b)
    assert p == pytest.approx(d, abs=1e-7)
    assert np.all(lam >= -1e-9)
    assert np.allclose(c + A.T @ lam, 0, atol=1e-7)
    assert np.allclose(lam * (A @ x - b), 0, atol=1e-6)


def test_lp_weak_duality_for_any_feasible_pair():
    c, A, b = random_feasible_lp(seed=7)
    x, p = lp_primal(c, A, b)
    lam, d = lp_dual(c, A, b)
    # perturb x inside the feasible region toward an interior point
    x_in = x * 0.5
    if np.all(A @ x_in <= b + 1e-12):
        assert c @ x_in >= d - 1e-9
    assert p >= d - 1e-9


def test_chapter_lp_example():
    A = np.array([[1.0, 1.0], [1.0, 3.0], [1.0, 0.0], [-1.0, 0.0], [0.0, -1.0]])
    b = np.array([4.0, 6.0, 3.5, 0.0, 0.0])
    c = np.array([-2.0, -3.0])
    x, p = lp_primal(c, A, b)
    lam, d = lp_dual(c, A, b)
    assert np.allclose(x, [3, 1]) and p == pytest.approx(-9) and d == pytest.approx(-9)
    assert np.allclose(lam, [1.5, 0.5, 0, 0, 0], atol=1e-8)
    res = linprog(c, A_ub=A, b_ub=b, bounds=[(None, None)] * 2, method="highs")
    assert np.allclose(-res.ineqlin.marginals, lam, atol=1e-8)


@pytest.mark.parametrize("seed", range(4))
def test_qp_strong_duality_and_primal_recovery(seed):
    r = np.random.default_rng(seed)
    M = r.normal(size=(4, 4))
    Q = M @ M.T + np.eye(4)
    c, A, b = r.normal(size=4), r.normal(size=(6, 4)), r.uniform(0.5, 2, size=6)
    x, p = qp_primal(Q, c, A, b)
    lam, d, xd = qp_dual(Q, c, A, b)
    assert p == pytest.approx(d, abs=1e-6)
    assert np.allclose(x, xd, atol=1e-4)
    assert np.all(lam >= -1e-9)
    assert np.allclose(lam * (A @ xd - b), 0, atol=1e-5)


def test_dual_function_is_concave_and_below_primal_even_for_nonconvex_problem():
    # min (x^2 - 1)^2 subject to 0.2 - x <= 0 is non-convex; q(lam) = min_x f + lam (0.2 - x)
    xs = np.linspace(-3, 3, 60001)
    f = (xs**2 - 1) ** 2
    lams = np.linspace(0, 8, 81)
    q = np.array([np.min(f + l * (0.2 - xs)) for l in lams])
    assert np.all(np.diff(q, 2) <= 1e-9)             # concave
    p_star = np.min(f[xs >= 0.2])
    assert q.max() <= p_star + 1e-9


def test_conjugate_closed_forms():
    grid = np.linspace(-8, 8, 160001)
    s = np.array([-1.5, 0.0, 0.7, 2.0])
    assert np.allclose(conjugate_grid(lambda x: 0.5 * x**2, s, grid), 0.5 * s**2, atol=1e-6)
    pos = np.array([0.5, 1.0, 2.0, 4.0])
    assert np.allclose(conjugate_grid(np.exp, pos, grid), pos * np.log(pos) - pos, atol=1e-6)
    Q = np.array([[2.0, 0.3], [0.3, 1.0]])
    sv = np.array([0.7, -0.4])
    g1 = np.linspace(-6, 6, 1201)
    X1, X2 = np.meshgrid(g1, g1)
    vals = sv[0] * X1 + sv[1] * X2 - 0.5 * (Q[0, 0] * X1**2 + 2 * Q[0, 1] * X1 * X2 + Q[1, 1] * X2**2)
    assert vals.max() == pytest.approx(0.5 * sv @ np.linalg.solve(Q, sv), abs=1e-4)


def test_negative_entropy_conjugate_is_log_sum_exp():
    sv = rng.normal(size=3)
    from scipy.optimize import minimize as mn
    f = lambda x: np.sum(x * np.log(np.clip(x, 1e-300, None)))
    res = mn(lambda x: -(sv @ x - f(x)), np.ones(3) / 3, method="SLSQP",
             bounds=[(0, 1)] * 3, constraints=[{"type": "eq", "fun": lambda x: x.sum() - 1}], options={"ftol": 1e-14})
    assert -res.fun == pytest.approx(np.log(np.exp(sv).sum()), abs=1e-6)
    assert np.allclose(res.x, np.exp(sv) / np.exp(sv).sum(), atol=1e-4)


def test_norm_conjugate_is_indicator_of_dual_ball():
    grid = np.linspace(-10, 10, 20001)
    inside = conjugate_grid(np.abs, np.array([-1.0, -0.3, 0.0, 0.9]), grid)
    outside = conjugate_grid(np.abs, np.array([1.5]), grid)
    assert np.allclose(inside, 0, atol=1e-9)
    assert outside[0] == pytest.approx(0.5 * 10)       # grows with the grid, a stand-in for +infinity


def test_fenchel_young_and_equality_at_the_gradient():
    grid = np.linspace(-6, 6, 12001)
    f = lambda x: 0.5 * x**2 + np.sin(x) * 0.3        # convex (f'' >= 0.7)
    for x0 in (-1.3, 0.4, 2.0):
        for s in (-2.0, 0.5, 1.7):
            assert f(x0) + conjugate_grid(f, np.array([s]), grid)[0] >= s * x0 - 1e-9
        s_star = x0 + 0.3 * np.cos(x0)
        assert f(x0) + conjugate_grid(f, np.array([s_star]), grid)[0] == pytest.approx(s_star * x0, abs=1e-4)


def test_biconjugate_equals_f_for_convex_and_envelope_for_nonconvex():
    g = np.linspace(-2, 2, 401)
    sg = np.linspace(-40, 40, 4001)
    convex = lambda x: x**2 + np.abs(x)
    assert np.allclose(biconjugate_grid(convex, g, sg), convex(g), atol=2e-3)
    well = lambda x: (x**2 - 1) ** 2
    env = biconjugate_grid(well, g, sg)
    assert np.all(env <= well(g) + 1e-9)
    assert env[200] == pytest.approx(0.0, abs=1e-6)       # flat at the origin
    assert abs(env[380] - well(g[380])) < 1e-2            # equal to f where f is convex and outside the dip


def test_ridge_dual_equals_primal():
    X, y = rng.normal(size=(7, 15)), rng.normal(size=7)
    lam = 0.9
    w = ridge_primal(X, y, lam)
    alpha, d, w2 = ridge_dual(X, y, lam)
    p = 0.5 * np.sum((X @ w - y) ** 2) + 0.5 * lam * w @ w
    assert d == pytest.approx(p) and np.allclose(w, w2)
    X2 = rng.normal(size=(30, 4))
    y2 = rng.normal(size=30)
    assert np.allclose(ridge_primal(X2, y2, 0.5), ridge_dual(X2, y2, 0.5)[2])


def test_exercise_solutions():
    assert not has_saddle_point(np.array([[3.0, 1.0, 4.0], [2.0, 5.0, 0.0]]))
    assert has_saddle_point(np.array([[1.0, 2.0], [0.0, 3.0]]))
    x, lam, p, d = small_lp_duality()
    assert np.allclose(x, [2, 0]) and p == pytest.approx(2) and d == pytest.approx(2)
    assert np.allclose(lam, [1, 0, 1], atol=1e-8)
    grid = np.linspace(-3, 3, 60001)
    s = np.array([-1.5, 0.5, 2.0])
    assert np.allclose(quartic_conjugate(s), conjugate_grid(lambda x: x**4 / 4, s, grid), atol=1e-4)
    v, a, c = np.array([2.0, 1.0, -1.0]), np.array([1.0, 2.0, 0.5]), 1.0
    p_half = project_halfspace(v, a, c)
    x_qp, _ = qp_primal(np.eye(3), -v, a[None, :], np.array([c]))
    assert np.allclose(p_half, x_qp, atol=1e-5) and a @ p_half == pytest.approx(c)
    inside = np.array([0.0, 0.0, 0.0])
    assert np.allclose(project_halfspace(inside, a, c), inside)
    gg = np.linspace(-2, 2, 401)
    fw = lambda x: np.minimum((x - 1) ** 2, (x + 1) ** 2)
    env = convex_envelope(fw, gg)
    assert env[200] == pytest.approx(0.0, abs=1e-3)
    assert np.all(env <= fw(gg) + 1e-9)
