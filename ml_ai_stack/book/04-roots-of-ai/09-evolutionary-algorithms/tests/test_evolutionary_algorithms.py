import numpy as np
import pytest
from scipy.optimize import differential_evolution as scipy_de
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from evolution_solutions import (brute_force_tsp, centered_ranks, es_gradient_ranked,
                                 onemax_scaling, order_crossover, schema_defining_length,
                                 schema_order, schema_survival_factor, tour_length,
                                 tournament_win_prob, tsp_ga)
from evolutionary_algorithms import (bit_flip, differential_evolution, es_gradient,
                                     es_minimize, genetic_algorithm, knapsack_fitness,
                                     knapsack_optimum, mu_comma_lambda_es, one_max,
                                     one_plus_one_es, one_point_crossover, rastrigin,
                                     roulette_select, sphere, tournament_select,
                                     uniform_crossover)


def test_ga_solves_onemax_and_best_is_monotone_with_elitism():
    r = genetic_algorithm(one_max, 40, pop_size=50, generations=60, rng=np.random.default_rng(0))
    assert r.best_fitness == 40
    assert all(b >= a for a, b in zip(r.best_history, r.best_history[1:]))
    assert r.evaluations == 50 + 60 * 49


def test_ga_deterministic_given_seed():
    a = genetic_algorithm(one_max, 30, rng=np.random.default_rng(5))
    b = genetic_algorithm(one_max, 30, rng=np.random.default_rng(5))
    assert (a.best == b.best).all() and a.best_history == b.best_history


@pytest.mark.parametrize("sel,cross", [("tournament", "uniform"), ("roulette", "one_point")])
def test_ga_variants_improve_on_random(sel, cross):
    r = genetic_algorithm(one_max, 30, pop_size=40, generations=50, selection=sel, crossover=cross,
                          rng=np.random.default_rng(1))
    assert r.best_fitness >= 27 and r.mean_history[-1] > r.mean_history[0] + 5


def test_operators_preserve_length_and_alphabet():
    rng = np.random.default_rng(0)
    a, b = rng.integers(0, 2, 20), rng.integers(0, 2, 20)
    for op in (one_point_crossover, uniform_crossover):
        c, d = op(a, b, rng)
        assert len(c) == len(d) == 20 and set(c) <= {0, 1}
        assert (c + d == a + b).all()              # the two children share the parents' bits
    assert (bit_flip(a, 0.0, rng) == a).all() and (bit_flip(a, 1.0, rng) == 1 - a).all()


def test_tournament_formula_matches_simulation():
    N, k = 10, 3
    fitness = np.arange(N, 0, -1).astype(float)
    wins = np.bincount(tournament_select(fitness, k, 200_000, np.random.default_rng(1)), minlength=N) / 200_000
    theory = np.array([tournament_win_prob(N, k, r) for r in range(1, N + 1)])
    assert theory.sum() == pytest.approx(1)
    assert np.abs(wins - theory).max() < 0.005


def test_roulette_proportional():
    fit = np.array([1.0, 3.0, 6.0])
    counts = np.bincount(roulette_select(fit, 100_000, np.random.default_rng(0)), minlength=3) / 100_000
    assert counts == pytest.approx([0.1, 0.3, 0.6], abs=0.01)


def test_knapsack_ga_matches_dynamic_programming():
    rng = np.random.default_rng(1)
    n = 25
    weights, values = rng.integers(5, 40, n), rng.integers(10, 100, n)
    cap = int(weights.sum() * 0.4)
    exact = knapsack_optimum(values, weights, cap)
    r = genetic_algorithm(knapsack_fitness(values, weights, cap), n, pop_size=100, generations=150,
                          rng=np.random.default_rng(0))
    assert r.best_fitness == exact and weights @ r.best <= cap


def test_knapsack_dp_small_case():
    assert knapsack_optimum([60, 100, 120], [10, 20, 30], 50) == 220


def test_one_plus_one_es_converges_on_sphere_and_sigma_shrinks():
    r = one_plus_one_es(sphere, np.full(10, 3.0), 1.0, 2000, np.random.default_rng(0))
    assert r.f < 1e-15 and r.sigma_history[-1] < 1e-6
    assert min(r.history) == r.history[-1] and all(b <= a for a, b in zip(r.history, r.history[1:]))


def test_one_fifth_rule_stationary_success_rate():
    r = one_plus_one_es(sphere, np.full(10, 3.0), 1.0, 3000, np.random.default_rng(2))
    rate = np.mean(np.diff(r.history[500:]) < 0)
    assert 0.1 < rate < 0.3


def test_mu_comma_lambda_es_converges():
    r = mu_comma_lambda_es(sphere, np.full(10, 3.0), 1.0, 5, 20, 300, np.random.default_rng(0))
    assert r.f < 1e-10 and r.evaluations == 1 + 300 * 20


def test_es_gradient_matches_true_gradient_on_quadratic():
    A = np.diag([1.0, 2.0, 3.0, 4.0, 5.0])
    b = np.arange(5.0)
    f = lambda th: float(th @ A @ th + b @ th)
    theta = np.ones(5)
    g = es_gradient(f, theta, 0.5, 100_000, np.random.default_rng(0))
    truth = 2 * A @ theta + b
    assert np.linalg.norm(g - truth) / np.linalg.norm(truth) < 0.02


def test_es_gradient_error_shrinks_with_samples():
    f = lambda th: float(np.sum(th ** 2))
    theta = np.ones(4)
    errs = [np.linalg.norm(es_gradient(f, theta, 0.3, n, np.random.default_rng(3)) - 2 * theta)
            for n in (10, 1000, 100_000)]
    assert errs[0] > errs[1] > errs[2]


def test_es_trains_logistic_regression_close_to_gradient_descent():
    X, y = load_breast_cancer(return_X_y=True)
    Xb = np.c_[StandardScaler().fit_transform(X), np.ones(len(X))]
    loss = lambda w: float(np.mean(np.logaddexp(0, Xb @ w) - y * (Xb @ w)))
    es = es_minimize(loss, np.zeros(31), 0.1, 0.2, 300, 20, np.random.default_rng(0))
    w = np.zeros(31)
    for _ in range(300):
        w -= 0.2 * Xb.T @ (1 / (1 + np.exp(-(Xb @ w))) - y) / len(y)
    ref = LogisticRegression(C=1e6, max_iter=5000).fit(Xb[:, :-1], y)
    w_ref = np.r_[ref.coef_[0], ref.intercept_]
    assert loss(w_ref) < es.f < 0.1 and abs(es.f - loss(w)) < 0.02
    assert np.mean((Xb @ es.x > 0) == y) > 0.97


def test_rastrigin_known_values():
    assert rastrigin(np.zeros(5)) == pytest.approx(0)
    assert rastrigin(np.ones(5)) == pytest.approx(5)      # 10 n + sum(1 - 10 cos(2 pi)) = 5


def test_de_solves_rastrigin_with_low_cr_and_beats_local_search():
    bounds = np.array([[-5.12, 5.12]] * 5)
    for seed in range(3):
        r = differential_evolution(rastrigin, bounds, pop_size=50, generations=300, F=0.5, CR=0.2,
                                   rng=np.random.default_rng(seed))
        assert r.f < 1e-6
        rng = np.random.default_rng(seed)
        local = one_plus_one_es(rastrigin, rng.uniform(-5.12, 5.12, 5), 0.5, 5000, rng)
        assert local.f > 10


def test_de_agrees_with_scipy_on_sphere():
    bounds = np.array([[-5.0, 5.0]] * 4)
    ours = differential_evolution(sphere, bounds, pop_size=40, generations=300, rng=np.random.default_rng(0))
    theirs = scipy_de(sphere, bounds, strategy="rand1bin", popsize=10, maxiter=300, tol=0, polish=False, seed=0)
    assert ours.f < 1e-10 and theirs.fun < 1e-10


def test_de_respects_bounds():
    bounds = np.array([[1.0, 2.0]] * 3)
    r = differential_evolution(sphere, bounds, pop_size=20, generations=50, rng=np.random.default_rng(0))
    assert (r.x >= 1).all() and (r.x <= 2).all()


# ---- exercise solutions ----

def test_schema_helpers():
    assert schema_order("1*0**1") == 3 and schema_defining_length("1*0**1") == 5
    assert schema_survival_factor("1*0**1", 0.7, 0.01) == pytest.approx(0.27)
    assert schema_defining_length("***") == 0


def test_tournament_win_prob_values():
    assert tournament_win_prob(5, 2, 1) == pytest.approx(0.36)
    assert tournament_win_prob(5, 3, 1) == pytest.approx(1 - 0.8 ** 3)
    assert sum(tournament_win_prob(7, 4, r) for r in range(1, 8)) == pytest.approx(1)


def test_order_crossover_gives_permutation():
    rng = np.random.default_rng(0)
    a, b = rng.permutation(10), rng.permutation(10)
    for _ in range(50):
        c = order_crossover(a, b, rng)
        assert sorted(c) == list(range(10))


def test_tsp_ga_finds_optimum():
    rng = np.random.default_rng(0)
    pts = rng.random((8, 2))
    dist = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    opt = brute_force_tsp(dist)
    for seed in range(3):
        tour, length = tsp_ga(dist, rng=np.random.default_rng(seed))
        assert sorted(tour) == list(range(8))
        assert length == pytest.approx(tour_length(tour, dist))
        assert length == pytest.approx(opt)


def test_onemax_scaling_is_n_log_n():
    rows = onemax_scaling(sizes=(25, 50, 100), runs=10)
    ratios = [r[2] for r in rows]
    assert all(1.5 < r < 3.5 for r in ratios)


def test_ranked_es_gradient_invariant_to_monotone_transform():
    f = lambda t: float(np.sum(t ** 2))
    theta = np.ones(3)
    g1 = es_gradient_ranked(f, theta, 0.1, 50, np.random.default_rng(0))
    g2 = es_gradient_ranked(lambda t: f(t) ** 3 + 5, theta, 0.1, 50, np.random.default_rng(0))
    assert g1 == pytest.approx(g2)
    assert (g1 > 0).all()
    assert centered_ranks(np.array([5.0, 1.0, 3.0])).tolist() == [0.5, -0.5, 0.0]
