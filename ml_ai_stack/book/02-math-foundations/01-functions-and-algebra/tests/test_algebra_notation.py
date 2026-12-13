import math
import random

import numpy as np
import pytest
import sympy as sp
from scipy.special import expit, logit as sp_logit

from algebra_notation import (compose, invert_increasing, log_likelihood, logit, mean,
                              product, sigmoid, solve_quadratic, summation)
from algebra_notation_solutions import (geometric_sum, hand_answers, softplus,
                                        softplus_inverse, steps_to_reach,
                                        sum_sq_dev_direct, sum_sq_dev_shortcut)


def test_compose_order():
    f = lambda x: 2 * x + 1
    g = lambda x: x ** 2
    assert compose(g, f)(3) == 49
    assert compose(f, g)(3) == 19


def test_invert_increasing_matches_known_inverses():
    assert invert_increasing(lambda x: 2 * x + 1, 7, -100, 100) == pytest.approx(3, abs=1e-9)
    assert invert_increasing(math.exp, 5.0, -10, 10) == pytest.approx(math.log(5.0), abs=1e-9)
    assert invert_increasing(lambda x: x ** 3 + x, 10, 0, 10) == pytest.approx(2, abs=1e-9)
    with pytest.raises(ValueError):
        invert_increasing(math.exp, -1.0, 0, 1)


def test_sigmoid_matches_scipy_and_is_stable():
    zs = np.linspace(-700, 700, 1401)
    ours = np.array([sigmoid(z) for z in zs])
    assert np.allclose(ours, expit(zs), rtol=1e-12, atol=1e-300)
    assert sigmoid(-1000) >= 0.0 and sigmoid(1000) == 1.0


def test_logit_is_inverse_of_sigmoid():
    rng = random.Random(0)
    for _ in range(200):
        p = rng.uniform(1e-6, 1 - 1e-6)
        assert sigmoid(logit(p)) == pytest.approx(p, rel=1e-9)
        assert logit(p) == pytest.approx(float(sp_logit(p)), rel=1e-9, abs=1e-12)
    with pytest.raises(ValueError):
        logit(1.0)


def test_logit_derivation_symbolically():
    z, p = sp.symbols("z p", positive=True)
    sig = 1 / (1 + sp.exp(-z))
    assert sp.simplify(sig.subs(z, sp.log(p / (1 - p))) - p) == 0


def test_sums_and_products():
    for n in range(0, 50):
        assert summation(lambda i: i, 1, n) == n * (n + 1) / 2
    assert product(lambda i: i, 1, 6) == math.factorial(6)
    assert summation(lambda i: i, 5, 4) == 0.0 and product(lambda i: i, 5, 4) == 1.0
    assert mean([2.0, 4.0, 9.0]) == 5.0
    with pytest.raises(ValueError):
        mean([])


def test_log_likelihood_avoids_underflow():
    probs = [0.1] * 400
    assert math.prod(probs) == 0.0
    assert log_likelihood(probs) == pytest.approx(400 * math.log(0.1))


def test_solve_quadratic_against_numpy():
    rng = random.Random(3)
    for _ in range(200):
        a, b, c = (rng.uniform(-5, 5) for _ in range(3))
        if abs(a) < 1e-3:
            continue
        roots = solve_quadratic(a, b, c)
        if b * b - 4 * a * c > 1e-9:
            assert np.allclose(roots, np.sort(np.roots([a, b, c]).real))
            for r in roots:
                assert a * r * r + b * r + c == pytest.approx(0, abs=1e-8)
        elif b * b - 4 * a * c < -1e-9:
            assert roots == ()
    assert solve_quadratic(1, -2, 1) == (1.0,)


def test_hand_answers():
    a, b, c, d, e = hand_answers()
    assert a == pytest.approx(math.log(math.e ** 3 * math.e ** -1))
    assert b == pytest.approx(math.log2(8 * 32))
    assert c == pytest.approx(math.log(math.sqrt(math.e)))
    assert d == sum(2 * i + 1 for i in range(1, 5))
    assert e == math.prod(2 ** i for i in range(1, 4))


def test_sigmoid_symmetry():
    for z in np.linspace(-30, 30, 61):
        assert sigmoid(-z) == pytest.approx(1 - sigmoid(z), abs=1e-15)
    for p in (0.01, 0.3, 0.77):
        assert logit(1 - p) == pytest.approx(-logit(p))


def test_softplus_round_trip_and_domain():
    for x in [-30.0, -2.0, 0.0, 1e-8, 3.0, 50.0, 700.0]:
        y = softplus(x)
        assert y > 0
        assert softplus_inverse(y) == pytest.approx(x, rel=1e-9, abs=1e-12)
    assert softplus(1000.0) == pytest.approx(1000.0)
    assert softplus_inverse(1000.0) == pytest.approx(1000.0)
    assert softplus_inverse(40.0) == pytest.approx(40.0)
    assert softplus(2.0) == pytest.approx(math.log(1 + math.e ** 2))
    with pytest.raises(ValueError):
        softplus_inverse(0.0)


def test_sum_sq_dev_identity():
    rng = np.random.default_rng(0)
    for _ in range(50):
        xs = list(rng.normal(size=rng.integers(1, 30)))
        assert sum_sq_dev_shortcut(xs) == pytest.approx(sum_sq_dev_direct(xs), abs=1e-9)
        assert sum_sq_dev_direct(xs) == pytest.approx(np.var(xs) * len(xs), abs=1e-9)


def test_steps_to_reach_matches_brute_force():
    for eta0, gamma, eta_min in [(0.1, 0.9, 1e-3), (1.0, 0.5, 0.25), (0.01, 0.99, 1e-4), (0.5, 0.5, 0.6)]:
        t = 0
        while eta0 * gamma ** t > eta_min:
            t += 1
        assert steps_to_reach(eta0, gamma, eta_min) == t
    with pytest.raises(ValueError):
        steps_to_reach(1.0, 1.5, 0.1)


def test_geometric_sum():
    for gamma in (0.1, 0.5, 0.9, 0.999, 1.0, 2.0):
        for T in (0, 1, 5, 40):
            assert geometric_sum(gamma, T) == pytest.approx(sum(gamma ** t for t in range(T)))
