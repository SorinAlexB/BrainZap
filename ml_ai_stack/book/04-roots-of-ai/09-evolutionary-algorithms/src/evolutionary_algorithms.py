"""Evolutionary algorithms from scratch: a genetic algorithm on bit strings, evolution
strategies on real vectors (the (1+1)-ES with the 1/5 success rule, a self-adaptive
(mu, lambda)-ES, and the gradient-estimating ES used for neural-network training)
and differential evolution.

All algorithms minimise or maximise a black-box function: they only call it, never
differentiate it. Every random choice comes from a numpy Generator you pass in.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

# ---------------------------------------------------------------------------
# Genetic algorithm on bit strings (maximisation)
# ---------------------------------------------------------------------------


@dataclass
class GAResult:
    best: np.ndarray
    best_fitness: float
    best_history: list[float] = field(default_factory=list)
    mean_history: list[float] = field(default_factory=list)
    evaluations: int = 0


def tournament_select(fitness: np.ndarray, k: int, n: int, rng: np.random.Generator) -> np.ndarray:
    """Indices of n winners; each winner is the fittest of k individuals drawn with replacement."""
    contenders = rng.integers(0, len(fitness), size=(n, k))
    return contenders[np.arange(n), np.argmax(fitness[contenders], axis=1)]


def roulette_select(fitness: np.ndarray, n: int, rng: np.random.Generator) -> np.ndarray:
    """Fitness-proportional selection (fitness must be non-negative)."""
    total = fitness.sum()
    p = np.full(len(fitness), 1 / len(fitness)) if total == 0 else fitness / total
    return rng.choice(len(fitness), size=n, p=p)


def one_point_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator):
    cut = int(rng.integers(1, len(a)))
    return np.concatenate([a[:cut], b[cut:]]), np.concatenate([b[:cut], a[cut:]])


def uniform_crossover(a: np.ndarray, b: np.ndarray, rng: np.random.Generator):
    mask = rng.random(len(a)) < 0.5
    return np.where(mask, a, b), np.where(mask, b, a)


def bit_flip(x: np.ndarray, rate: float, rng: np.random.Generator) -> np.ndarray:
    flips = rng.random(len(x)) < rate
    return np.where(flips, 1 - x, x)


def genetic_algorithm(fitness: Callable[[np.ndarray], float], n_bits: int, *, pop_size: int = 60,
                      generations: int = 100, p_crossover: float = 0.9,
                      p_mutation: float | None = None, tournament: int = 3, elitism: int = 1,
                      selection: str = "tournament", crossover: str = "one_point",
                      rng: np.random.Generator | None = None) -> GAResult:
    """Generational GA. Default mutation rate 1/n_bits flips one bit per child on average."""
    rng = rng or np.random.default_rng(0)
    p_mutation = 1 / n_bits if p_mutation is None else p_mutation
    cross = {"one_point": one_point_crossover, "uniform": uniform_crossover}[crossover]
    pop = rng.integers(0, 2, size=(pop_size, n_bits))
    fit = np.array([fitness(x) for x in pop], dtype=float)
    evaluations = pop_size
    res = GAResult(pop[fit.argmax()].copy(), float(fit.max()))
    for _ in range(generations):
        res.best_history.append(float(fit.max()))
        res.mean_history.append(float(fit.mean()))
        order = np.argsort(-fit)
        elite = pop[order[:elitism]].copy()
        n_children = pop_size - elitism
        if selection == "tournament":
            parents = tournament_select(fit, tournament, n_children + n_children % 2, rng)
        else:
            parents = roulette_select(fit - fit.min() if fit.min() < 0 else fit,
                                      n_children + n_children % 2, rng)
        children = []
        for i in range(0, len(parents), 2):
            a, b = pop[parents[i]], pop[parents[i + 1]]
            if rng.random() < p_crossover:
                a, b = cross(a, b, rng)
            children += [bit_flip(a, p_mutation, rng), bit_flip(b, p_mutation, rng)]
        pop = np.vstack([elite, np.array(children[:n_children])])
        fit = np.array([fitness(x) for x in pop], dtype=float)
        evaluations += n_children
        if fit.max() > res.best_fitness:
            res.best, res.best_fitness = pop[fit.argmax()].copy(), float(fit.max())
    res.best_history.append(float(fit.max()))
    res.mean_history.append(float(fit.mean()))
    res.evaluations = evaluations
    return res


def knapsack_fitness(values: np.ndarray, weights: np.ndarray, capacity: int) -> Callable:
    """Total value of the chosen items, minus a penalty proportional to any overweight."""
    penalty = float((values / weights).max())

    def fitness(x: np.ndarray) -> float:
        w, v = float(weights @ x), float(values @ x)
        return v - penalty * max(0.0, w - capacity)
    return fitness


def knapsack_optimum(values, weights, capacity: int) -> int:
    """Exact 0/1 knapsack by dynamic programming (the reference answer)."""
    best = [0] * (capacity + 1)
    for v, w in zip(values, weights):
        for c in range(capacity, int(w) - 1, -1):
            best[c] = max(best[c], best[c - int(w)] + int(v))
    return best[capacity]


# ---------------------------------------------------------------------------
# Evolution strategies on real vectors (minimisation)
# ---------------------------------------------------------------------------


@dataclass
class ESResult:
    x: np.ndarray
    f: float
    history: list[float]
    sigma_history: list[float]
    evaluations: int


def one_plus_one_es(f: Callable[[np.ndarray], float], x0, sigma0: float, iterations: int,
                    rng: np.random.Generator, target_success: float = 0.2) -> ESResult:
    """(1+1)-ES: one parent, one Gaussian-mutated child, keep the better.

    The step size follows the 1/5 success rule (Rechenberg): grow it after a
    success, shrink it after a failure, in the proportion that keeps the success
    rate at `target_success`.
    """
    x = np.asarray(x0, dtype=float)
    fx, sigma = f(x), float(sigma0)
    d = np.sqrt(len(x) + 1)
    hist, sig_hist = [fx], [sigma]
    for _ in range(iterations):
        y = x + sigma * rng.standard_normal(len(x))
        fy = f(y)
        success = fy < fx
        if success:
            x, fx = y, fy
        sigma *= np.exp(((1.0 if success else 0.0) - target_success) / (1 - target_success) / d)
        hist.append(fx)
        sig_hist.append(sigma)
    return ESResult(x, fx, hist, sig_hist, iterations + 1)


def mu_comma_lambda_es(f: Callable[[np.ndarray], float], x0, sigma0: float, mu: int, lam: int,
                       generations: int, rng: np.random.Generator) -> ESResult:
    """(mu, lambda)-ES with log-normal self-adaptation of each individual's step size.

    Each child picks a parent, mutates the parent's sigma by exp(tau N(0, 1)), then
    mutates the parent's position with the new sigma. The mu best children (parents
    are discarded: the comma) become the next parents.
    """
    n = len(x0)
    tau = 1 / np.sqrt(n)
    xs = np.tile(np.asarray(x0, dtype=float), (mu, 1))
    sigmas = np.full(mu, float(sigma0))
    best_x, best_f = xs[0].copy(), f(xs[0])
    evals, hist, sig_hist = 1, [best_f], [float(sigma0)]
    for _ in range(generations):
        parent = rng.integers(0, mu, size=lam)
        child_sigma = sigmas[parent] * np.exp(tau * rng.standard_normal(lam))
        child_x = xs[parent] + child_sigma[:, None] * rng.standard_normal((lam, n))
        fit = np.array([f(c) for c in child_x])
        evals += lam
        keep = np.argsort(fit)[:mu]
        xs, sigmas = child_x[keep], child_sigma[keep]
        if fit[keep[0]] < best_f:
            best_x, best_f = xs[0].copy(), float(fit[keep[0]])
        hist.append(best_f)
        sig_hist.append(float(sigmas.mean()))
    return ESResult(best_x, best_f, hist, sig_hist, evals)


def es_gradient(f: Callable[[np.ndarray], float], theta: np.ndarray, sigma: float, n_pairs: int,
                rng: np.random.Generator) -> np.ndarray:
    """Antithetic Monte Carlo estimate of the gradient of the smoothed objective
    E_eps[f(theta + sigma eps)], eps ~ N(0, I):

        g = 1 / (2 sigma n) * sum_i (f(theta + sigma e_i) - f(theta - sigma e_i)) e_i

    This is the estimator behind the "ES as an alternative to reinforcement learning"
    results (Salimans et al. 2017): one black-box evaluation per perturbation, no backprop.
    """
    eps = rng.standard_normal((n_pairs, len(theta)))
    plus = np.array([f(theta + sigma * e) for e in eps])
    minus = np.array([f(theta - sigma * e) for e in eps])
    return ((plus - minus)[:, None] * eps).sum(axis=0) / (2 * sigma * n_pairs)


def es_minimize(f: Callable[[np.ndarray], float], theta0, sigma: float, lr: float, iterations: int,
                n_pairs: int, rng: np.random.Generator) -> ESResult:
    """Gradient descent on the smoothed objective using `es_gradient`."""
    theta = np.asarray(theta0, dtype=float).copy()
    hist = [f(theta)]
    for _ in range(iterations):
        theta -= lr * es_gradient(f, theta, sigma, n_pairs, rng)
        hist.append(f(theta))
    return ESResult(theta, hist[-1], hist, [sigma] * len(hist), iterations * 2 * n_pairs + iterations + 1)


# ---------------------------------------------------------------------------
# Differential evolution (rand/1/bin, Storn & Price 1997), minimisation
# ---------------------------------------------------------------------------


def differential_evolution(f: Callable[[np.ndarray], float], bounds: np.ndarray, *, pop_size: int = 40,
                           generations: int = 200, F: float = 0.6, CR: float = 0.9,
                           rng: np.random.Generator | None = None) -> ESResult:
    """DE/rand/1/bin: mutant v = a + F (b - c) from three distinct random members,
    binomial crossover with the target at rate CR (one coordinate always taken from v),
    and the trial replaces the target if it is no worse."""
    rng = rng or np.random.default_rng(0)
    bounds = np.asarray(bounds, dtype=float)
    lo, hi = bounds[:, 0], bounds[:, 1]
    d = len(lo)
    pop = lo + rng.random((pop_size, d)) * (hi - lo)
    fit = np.array([f(x) for x in pop])
    evals, hist = pop_size, [float(fit.min())]
    for _ in range(generations):
        for i in range(pop_size):
            a, b, c = rng.choice([j for j in range(pop_size) if j != i], size=3, replace=False)
            v = np.clip(pop[a] + F * (pop[b] - pop[c]), lo, hi)
            cross = rng.random(d) < CR
            cross[rng.integers(d)] = True
            trial = np.where(cross, v, pop[i])
            ft = f(trial)
            evals += 1
            if ft <= fit[i]:
                pop[i], fit[i] = trial, ft
        hist.append(float(fit.min()))
    k = int(fit.argmin())
    return ESResult(pop[k].copy(), float(fit[k]), hist, [], evals)


# ---------------------------------------------------------------------------
# Test functions
# ---------------------------------------------------------------------------


def sphere(x: np.ndarray) -> float:
    return float(np.sum(np.asarray(x) ** 2))


def rastrigin(x: np.ndarray) -> float:
    """Many local minima on a grid of spacing 1; global minimum 0 at the origin."""
    x = np.asarray(x)
    return float(10 * len(x) + np.sum(x ** 2 - 10 * np.cos(2 * np.pi * x)))


def one_max(x: np.ndarray) -> float:
    return float(np.sum(x))
