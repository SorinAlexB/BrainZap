"""Reference solutions for the chapter 3.15 exercises.

Exercise 2 (M-bias). In T <- A -> M <- B -> Y the only backdoor path
T <- A -> M <- B -> Y is already blocked at the collider M. So the empty set is
valid, and so are {A}, {B}, {A, B}. Adjusting for M alone opens the path and is
invalid; {A, M}, {B, M} and {A, B, M} are valid again because A or B re-blocks it.
"Adjust for every pre-treatment variable" fails here: M is pre-treatment.

Exercise 1 (one table with a reversal). Easy cases: A 18/20 (90%), B 160/200 (80%).
Hard cases: A 90/180 (50%), B 8/20 (40%). A wins in both strata, but overall
A = 108/200 = 54% and B = 168/220 = 76%, because A got 90% of the hard cases.

Exercise 3. A single regression y ~ t + x with one coefficient on t estimates a
weighted average of the effects at each x, with weights proportional to
Var(T | X = x) = e(x)(1 - e(x)). Those weights peak where e(x) = 0.5, here at
x = 1.5, where the effect is 1 + 1.5 = 2.5, so the coefficient lands near 2
instead of the ATE 1.5. In Step 2 the effect was the same (+1) for everyone, so
any weighting gave the right answer. Standardization averages over the
distribution of X in the whole population instead.

Exercise 4. Under parallel trends the DiD between two pre-treatment periods (a
"placebo" DiD) should be near 0. If the treated group's untreated outcome grows
by g_T per period and the control's by g_C, every DiD over one period is biased
by g_T - g_C, and the placebo DiD estimates exactly that bias.
"""
from __future__ import annotations

import numpy as np

from causal_inference import diff_in_diff, fit_propensity


def is_simpson_reversal(successes: dict, totals: dict, a, b) -> bool:
    """True if a beats b within every stratum but b beats a in the aggregate (or the reverse)."""
    strata = sorted({z for (_, z) in totals})
    rate = lambda t, z: successes[(t, z)] / totals[(t, z)]
    within = [np.sign(rate(a, z) - rate(b, z)) for z in strata]
    agg = lambda t: sum(successes[(t, z)] for z in strata) / sum(totals[(t, z)] for z in strata)
    overall = np.sign(agg(a) - agg(b))
    return len(set(within)) == 1 and within[0] != 0 and overall == -within[0]


def _ols_predict(X_fit, y_fit, X_new):
    D = np.column_stack([np.ones(len(X_fit)), X_fit])
    w = np.linalg.lstsq(D, y_fit, rcond=None)[0]
    return np.column_stack([np.ones(len(X_new)), X_new]) @ w


def standardization_ate(t, y, X) -> float:
    """g-formula: fit E[Y | T = t, X] separately in each arm, predict both potential outcomes
    for every unit, and average the difference over everyone."""
    t, y = np.asarray(t, dtype=bool), np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(t), -1)
    mu1 = _ols_predict(X[t], y[t], X)
    mu0 = _ols_predict(X[~t], y[~t], X)
    return float((mu1 - mu0).mean())


def placebo_did(treat_period1, treat_period2, ctrl_period1, ctrl_period2) -> float:
    """DiD between two periods that are both before treatment: should be about 0 under parallel trends."""
    return diff_in_diff(treat_period1, treat_period2, ctrl_period1, ctrl_period2)


def aipw_ate(t, y, X, outcome_features=None) -> float:
    """Augmented IPW (doubly robust) ATE. Propensity: logistic on X. Outcome models:
    per-arm least squares on `outcome_features` (defaults to X). Consistent if either
    model is correct."""
    t_b = np.asarray(t, dtype=bool)
    y = np.asarray(y, dtype=float)
    X = np.asarray(X, dtype=float).reshape(len(y), -1)
    F = X if outcome_features is None else np.asarray(outcome_features, dtype=float).reshape(len(y), -1)
    e = fit_propensity(X, t_b)
    mu1 = _ols_predict(F[t_b], y[t_b], F)
    mu0 = _ols_predict(F[~t_b], y[~t_b], F)
    tf = t_b.astype(float)
    return float(np.mean(mu1 - mu0 + tf * (y - mu1) / e - (1 - tf) * (y - mu0) / (1 - e)))
