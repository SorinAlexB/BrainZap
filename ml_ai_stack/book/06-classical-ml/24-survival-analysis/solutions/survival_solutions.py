"""Reference solutions for the chapter 6.24 exercises.

Exercise 1 (km_steps). With the list of observed times and event flags, the Kaplan-Meier estimate only changes at
event times. At each one multiply the running product by (r - q) / r, where r is the number still at risk just
before that time (including the subjects who fail or are censored exactly then) and q the number of events.
Censored times lower later r but never change S.

Exercise 2 (exponential_rate_ci). The censored exponential log-likelihood is d log(rate) - rate * total_time, with d
the number of events and total_time the sum of all observed times, censored or not. Setting the derivative to 0 gives
rate = d / total_time. The second derivative is -d / rate^2, so the standard error is rate / sqrt(d). The number of
events, not the number of subjects, sets the precision.

Exercise 3 (cox_three_tests). The Wald, likelihood-ratio and score tests of H0: beta_j = 0 agree to first order in
large samples; they differ when the effect is large. The score test needs only the fit under H0, the Wald test only
the full fit, and the likelihood-ratio test both.

Exercise 4 (loglog_gap). Under proportional hazards S_1(t) = S_0(t)^HR, so log(-log S_1) - log(-log S_0) = log HR
for every t: the gap is constant. A trend in the gap means the hazard ratio changes with time.

Exercise 5 (nelson_aalen). With no covariates, the Breslow baseline sums d_k / r_k over event times, which is
the Nelson-Aalen estimator of the cumulative hazard. exp(-H) is close to the Kaplan-Meier curve; the two differ at
second order, since 1 - d/r and exp(-d/r) agree only for small d/r.

Exercise 6 (informative_median_bias). If the subjects about to fail drop out early, the people still at risk are
healthier than the population, so Kaplan-Meier overestimates survival. The median bias grows as drop-out gets
closer to the failure time.
"""
from __future__ import annotations

import numpy as np
from scipy import stats

from survival_scratch import cox_loglik, fit_cox, kaplan_meier


def km_steps(y, delta):
    """List of (event time, at risk, events, S-hat) for the Kaplan-Meier curve."""
    y, delta = np.asarray(y, float), np.asarray(delta, int)
    s, out = 1.0, []
    for t in np.unique(y[delta == 1]):
        r = int((y >= t).sum())
        q = int(((y == t) & (delta == 1)).sum())
        s *= (r - q) / r
        out.append((float(t), r, q, s))
    return out


def exponential_rate_ci(y, delta, level: float = 0.95):
    """Wald interval for the exponential rate from censored data: rate +- z * rate / sqrt(events)."""
    d, total = int(np.sum(delta)), float(np.sum(y))
    rate = d / total
    z = stats.norm.ppf(0.5 + level / 2)
    return rate, rate - z * rate / np.sqrt(d), rate + z * rate / np.sqrt(d)


def cox_three_tests(X, y, delta, j: int = 0):
    """Chi-square statistics (1 df) for beta_j = 0: Wald, likelihood ratio and score."""
    X = np.asarray(X, float)
    full = fit_cox(X, y, delta)
    wald = float((full.beta[j] / full.se[j]) ** 2)
    keep = [c for c in range(X.shape[1]) if c != j]
    b0 = np.zeros(X.shape[1])
    if keep:
        null = fit_cox(X[:, keep], y, delta)
        b0[keep], ll_null = null.beta, null.loglik
    else:
        ll_null = cox_loglik(b0, X, y, delta)
    lr = float(2 * (full.loglik - ll_null))
    _, g, H = cox_loglik(b0, X, y, delta, grad=True, hess=True)       # gradient is zero except in coordinate j
    score = float(g @ np.linalg.solve(-H, g))
    return wald, lr, score


def loglog_gap(y, delta, group, times):
    """log(-log S_1(t)) - log(-log S_0(t)) at each time, from two Kaplan-Meier curves."""
    s1 = kaplan_meier(y[group == 1], delta[group == 1]).at(times)
    s0 = kaplan_meier(y[group == 0], delta[group == 0]).at(times)
    return np.log(-np.log(s1)) - np.log(-np.log(s0))


def nelson_aalen(y, delta):
    """Cumulative hazard estimate: the sum of events / at risk over event times. Returns (times, H)."""
    y, delta = np.asarray(y, float), np.asarray(delta, int)
    times = np.unique(y[delta == 1])
    d = np.array([((y == t) & (delta == 1)).sum() for t in times], float)
    r = np.array([(y >= t).sum() for t in times], float)
    return times, np.cumsum(d / r)


def informative_median_bias(strength: float, n: int = 4000, seed: int = 0):
    """Event times Exp(mean 10); a subject drops out at V * T with V ~ U(1 - strength, 1 + strength).

    Returns (true median, Kaplan-Meier median); strength = 0 means nobody drops out before the event... except
    exactly at it, so the two agree. Larger strength means more subjects leave just before they would have failed.
    """
    rng = np.random.default_rng(seed)
    T = rng.exponential(10.0, n)
    C = T * rng.uniform(1 - strength, 1 + strength, n)
    y, d = np.minimum(T, C), (T <= C).astype(int)
    return float(np.median(T)), kaplan_meier(y, d).median()
