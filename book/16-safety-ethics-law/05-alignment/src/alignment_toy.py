"""Small, exact tools for the alignment chapter (16.5).

Everything here is deliberately tiny: a Bradley-Terry reward model fit by
gradient descent, best-of-n selection against a flawed proxy reward, the
KL-regularised optimal policy on a finite set of answers, a finite-horizon
"boat race" where a proxy reward can be gamed, and the zero-failure
confidence bound used when reading evaluation results.
"""
from __future__ import annotations

import numpy as np


def sigmoid(z):
    """Numerically stable logistic function."""
    z = np.asarray(z, dtype=float)
    out = np.empty_like(z)
    pos = z >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-z[pos]))
    ez = np.exp(z[~pos])
    out[~pos] = ez / (1.0 + ez)
    return out


# ---------------------------------------------------------------- reward model

def bradley_terry_prob(r_a, r_b):
    """P(answer a is preferred to answer b) = sigmoid(r_a - r_b)."""
    return sigmoid(np.asarray(r_a, dtype=float) - np.asarray(r_b, dtype=float))


def make_preferences(rng, w_true, n_pairs: int):
    """Sample answer pairs (feature vectors) and noisy human choices.

    Returns (winners, losers), two arrays of shape (n_pairs, d). The human
    prefers a over b with probability sigmoid(w_true . (a - b)), so the
    labels are noisy, as real preference data are.
    """
    d = len(w_true)
    a = rng.normal(size=(n_pairs, d))
    b = rng.normal(size=(n_pairs, d))
    p_a = bradley_terry_prob(a @ w_true, b @ w_true)
    a_wins = rng.random(n_pairs) < p_a
    winners = np.where(a_wins[:, None], a, b)
    losers = np.where(a_wins[:, None], b, a)
    return winners, losers


def bt_loss(w, winners, losers, l2: float = 0.0) -> float:
    """Mean of -log sigmoid(r(winner) - r(loser)) plus an optional L2 penalty."""
    margin = (winners - losers) @ w
    # -log sigmoid(m) = log(1 + exp(-m)) computed stably
    return float(np.mean(np.logaddexp(0.0, -margin)) + 0.5 * l2 * np.dot(w, w))


def fit_reward_model(winners, losers, lr: float = 0.5, steps: int = 500,
                     l2: float = 0.0):
    """Fit a linear reward r(x) = w . x by gradient descent on the BT loss."""
    diff = winners - losers
    w = np.zeros(diff.shape[1])
    for _ in range(steps):
        margin = diff @ w
        # d/dm of log(1 + exp(-m)) is -sigmoid(-m)
        grad = -(diff * sigmoid(-margin)[:, None]).mean(axis=0) + l2 * w
        w -= lr * grad
    return w


def preference_accuracy(w, winners, losers) -> float:
    """Fraction of pairs where the model ranks the recorded winner higher."""
    return float(np.mean((winners - losers) @ w > 0))


# ------------------------------------------------------- best-of-n and Goodhart

def best_of_n_true_reward(rng, n: int, trials: int, error_sampler):
    """Mean true reward of the answer with the highest proxy reward among n.

    Each answer has a true reward drawn from N(0, 1). The proxy reward is the
    true reward plus an error drawn by `error_sampler(rng, size)`.
    """
    true = rng.normal(size=(trials, n))
    proxy = true + error_sampler(rng, (trials, n))
    chosen = np.argmax(proxy, axis=1)
    return float(true[np.arange(trials), chosen].mean())


def gaussian_error(rng, size):
    """Well-behaved proxy error: light tails."""
    return rng.normal(scale=1.0, size=size)


def heavy_tail_error(rng, size, df: float = 1.5):
    """Exploitable proxy error: rare, huge over-estimates (Student t)."""
    return rng.standard_t(df, size=size)


# ------------------------------------------------- KL-regularised optimal policy

def kl_regularised_policy(pi_ref, rewards, beta: float):
    """Maximiser of E_pi[r] - beta * KL(pi || pi_ref) over distributions pi.

    The solution is pi(y) proportional to pi_ref(y) * exp(r(y) / beta).
    """
    logits = np.log(np.asarray(pi_ref, dtype=float)) + np.asarray(rewards) / beta
    logits -= logits.max()
    p = np.exp(logits)
    return p / p.sum()


def kl_divergence(p, q) -> float:
    """KL(p || q) in nats for distributions with q > 0 wherever p > 0."""
    p = np.asarray(p, dtype=float)
    q = np.asarray(q, dtype=float)
    mask = p > 0
    return float(np.sum(p[mask] * np.log(p[mask] / q[mask])))


# ------------------------------------------------------------- the boat race

def boat_race_best_return(horizon: int, length: int, target_pos: int,
                          target_reward: float, finish_reward: float,
                          target_respawns: bool = True, must_finish: bool = False):
    """Optimal total reward and finishing flag for a one-dimensional race.

    The boat starts at position 0 on a line 0..length and moves left or right
    one cell per step (it cannot leave the line). Entering `target_pos` pays
    `target_reward`; if `target_respawns` is False it pays only the first time.
    Entering `length` pays `finish_reward` and ends the episode. The episode
    also ends after `horizon` steps. Returns (best_total_reward, finishes),
    found by exhaustive dynamic programming over (step, position, collected).
    Ties are broken toward finishing, so `finishes` is False only when NO
    optimal strategy finishes the race. With `must_finish=True` only strategies
    that reach `length` count (the best return is -inf if none can).
    """
    from functools import lru_cache

    @lru_cache(maxsize=None)
    def best(step, pos, collected):
        if step == horizon:
            return (float("-inf") if must_finish else 0.0), False
        options = []
        for nxt in (pos - 1, pos + 1):
            if nxt < 0 or nxt > length:
                continue
            gain = 0.0
            new_collected = collected
            if nxt == target_pos and (target_respawns or not collected):
                gain += target_reward
                new_collected = True
            if nxt == length:
                options.append((gain + finish_reward, True))
            else:
                future, fin = best(step + 1, nxt, new_collected)
                options.append((gain + future, fin))
        return max(options)  # highest total; on a tie, the option that finishes

    return best(0, 0, False)


# ------------------------------------------------------------------ evaluation

def zero_failure_upper_bound(n_tests: int, confidence: float = 0.95) -> float:
    """Largest failure rate still compatible with seeing 0 failures in n tests.

    Solves (1 - p)^n = 1 - confidence for p (one-sided exact bound).
    """
    if n_tests <= 0:
        raise ValueError("n_tests must be positive")
    return float(1.0 - (1.0 - confidence) ** (1.0 / n_tests))
