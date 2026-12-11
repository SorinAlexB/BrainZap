import math

import numpy as np
import pytest
from scipy import integrate

from integration import cumulative_trapezoid, monte_carlo, riemann_sum, trapezoid
from integration_solutions import (ball_volume_exact, ball_volume_mc, estimate_pi,
                                   exercise1, prob_wait_at_most, samples_for_pi_se, simpson)


def test_riemann_sums_on_x_squared_by_hand():
    f = lambda x: x**2
    assert riemann_sum(f, 0, 1, 4, "left") == pytest.approx(14 / 64)
    assert riemann_sum(f, 0, 1, 4, "right") == pytest.approx(30 / 64)
    assert riemann_sum(f, 0, 1, 4, "midpoint") == pytest.approx(21 / 64)


@pytest.mark.parametrize("n", [1, 3, 10, 100])
def test_midpoint_error_formula_is_exact_for_quadratic(n):
    # f'' = 2 is constant, so the error formula holds with equality.
    h = 1 / n
    assert 1 / 3 - riemann_sum(lambda x: x**2, 0, 1, n) == pytest.approx(h * h * 2 / 24)
    assert 1 / 3 - trapezoid(lambda x: x**2, 0, 1, n) == pytest.approx(-h * h * 2 / 12)


def test_trapezoid_matches_numpy():
    x = np.linspace(-1, 3, 41)
    assert trapezoid(np.sin, -1, 3, 40) == pytest.approx(np.trapezoid(np.sin(x), x))


def test_convergence_rates():
    exact = math.e - 1
    e = [abs(riemann_sum(np.exp, 0, 1, n, "left") - exact) for n in (100, 200)]
    assert e[0] / e[1] == pytest.approx(2, rel=0.01)
    e = [abs(trapezoid(np.exp, 0, 1, n) - exact) for n in (100, 200)]
    assert e[0] / e[1] == pytest.approx(4, rel=0.01)


def test_cumulative_trapezoid_matches_scipy_and_ftc():
    x = np.linspace(0, 3, 301)
    y = np.cos(x)
    ours = cumulative_trapezoid(y, x)
    assert np.allclose(ours, integrate.cumulative_trapezoid(y, x, initial=0))
    assert ours[-1] == pytest.approx(math.sin(3.0), abs=1e-4)


def test_monte_carlo_is_unbiased_and_standard_error_is_honest():
    rng = np.random.default_rng(0)
    exact = math.e - 1
    hits = 0
    for _ in range(200):
        est, se = monte_carlo(lambda u: np.exp(u[:, 0]), [0.0], [1.0], 2000, rng)
        hits += abs(est - exact) <= 2 * se
    assert 0.9 <= hits / 200 <= 1.0  # about 95% of 2-SE intervals should cover


def test_monte_carlo_volume_factor():
    est, _ = monte_carlo(lambda u: np.ones(len(u)), [0.0, -1.0], [2.0, 2.0], 100, np.random.default_rng(1))
    assert est == pytest.approx(6.0)


def test_riemann_rejects_bad_n():
    with pytest.raises(ValueError):
        riemann_sum(np.exp, 0, 1, 0)


def test_exercise1():
    exact, est, predicted = exercise1()
    assert exact == 6.0
    assert exact - est == pytest.approx(predicted)


def test_exercise2():
    exact, approx = prob_wait_at_most(2.0, 100)
    assert exact == pytest.approx(integrate.quad(lambda x: math.exp(-x), 0, 2)[0])
    assert abs(exact - approx) < 1e-4


def test_exercise3_simpson():
    exact = math.e - 1
    errs = [abs(simpson(np.exp, 0, 1, n) - exact) for n in (8, 16)]
    assert errs[0] / errs[1] == pytest.approx(16, rel=0.02)
    x = np.linspace(0, 1, 17)
    assert simpson(np.exp, 0, 1, 16) == pytest.approx(integrate.simpson(np.exp(x), x=x))
    assert simpson(lambda x: x**3, 0, 2, 2) == pytest.approx(4.0)  # exact for cubics
    with pytest.raises(ValueError):
        simpson(np.exp, 0, 1, 3)


def test_exercise4_pi():
    est, se = estimate_pi(200_000, seed=3)
    assert abs(est - math.pi) < 4 * se
    assert se == pytest.approx(4 * math.sqrt(math.pi / 4 * (1 - math.pi / 4) / 200_000), rel=0.02)
    assert 2_600_000 < samples_for_pi_se(0.001) < 2_800_000


def test_exercise5_ball_volume():
    assert ball_volume_exact(2) == pytest.approx(math.pi)
    assert ball_volume_exact(3) == pytest.approx(4 / 3 * math.pi)
    rel = []
    for d in (2, 5, 10):
        est, se = ball_volume_mc(d, 200_000, seed=d)
        assert abs(est - ball_volume_exact(d)) < 4 * se
        rel.append(se / ball_volume_exact(d))
    assert rel[0] < rel[1] < rel[2]
