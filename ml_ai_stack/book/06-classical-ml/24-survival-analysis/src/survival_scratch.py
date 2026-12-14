"""Survival analysis from scratch: censored likelihoods, Kaplan-Meier, log-rank, Cox regression.

Conventions. y is the observed time min(T, C), delta is 1 if the event was seen and 0 if the
subject was censored, X is an (n, p) covariate matrix. Ties in event times are handled with
Breslow's rule: every tied event uses the full risk set at that time.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import optimize, stats


# ---------------------------------------------------------------- simulation and parametric fits

def simulate_censored_exponential(n: int, rate: float, censor_rate: float, rng: np.random.Generator):
    """Event times Exp(rate), independent censoring times Exp(censor_rate). Returns (y, delta)."""
    T = rng.exponential(1 / rate, n)
    C = rng.exponential(1 / censor_rate, n)
    return np.minimum(T, C), (T <= C).astype(int)


def exponential_mle(y: np.ndarray, delta: np.ndarray) -> float:
    """Maximum-likelihood rate with censoring: events divided by total time at risk."""
    return float(np.sum(delta) / np.sum(y))


def weibull_negloglik(params, y, delta) -> float:
    """params = (log shape, log scale). h(t) = (k/s)(t/s)^(k-1), H(t) = (t/s)^k."""
    k, s = np.exp(params)
    log_h = np.log(k / s) + (k - 1) * np.log(y / s)
    return -float(np.sum(delta * log_h - (y / s) ** k))


def fit_weibull(y: np.ndarray, delta: np.ndarray):
    """Numerical MLE of a Weibull model with censoring. Returns (shape, scale, log-likelihood)."""
    res = optimize.minimize(weibull_negloglik, x0=np.log([1.0, np.mean(y)]), args=(y, delta), method="Nelder-Mead",
                            options={"xatol": 1e-8, "fatol": 1e-10, "maxiter": 2000})
    k, s = np.exp(res.x)
    return float(k), float(s), -float(res.fun)


# ---------------------------------------------------------------- Kaplan-Meier and the log-rank test

@dataclass
class KMResult:
    times: np.ndarray      # distinct event times
    n_risk: np.ndarray     # r_k, subjects with y >= t_k
    n_event: np.ndarray    # q_k, events at t_k
    surv: np.ndarray       # S-hat(t_k)
    se: np.ndarray         # Greenwood standard error

    def at(self, t) -> np.ndarray:
        """Step function value S-hat(t); equals 1 before the first event."""
        idx = np.searchsorted(self.times, np.atleast_1d(t), side="right") - 1
        return np.where(idx >= 0, self.surv[np.maximum(idx, 0)], 1.0)

    def median(self) -> float:
        """Smallest event time with S-hat <= 0.5, or inf if the curve never gets there."""
        below = np.flatnonzero(self.surv <= 0.5)
        return float(self.times[below[0]]) if below.size else float("inf")


def kaplan_meier(y: np.ndarray, delta: np.ndarray) -> KMResult:
    y, delta = np.asarray(y, float), np.asarray(delta, int)
    times = np.unique(y[delta == 1])
    r = np.array([(y >= t).sum() for t in times], float)
    q = np.array([((y == t) & (delta == 1)).sum() for t in times], float)
    surv = np.cumprod(1 - q / r)
    with np.errstate(divide="ignore", invalid="ignore"):
        green = np.cumsum(q / (r * (r - q)))               # Greenwood's sum; inf when everyone at risk fails
        se = surv * np.sqrt(green)
    return KMResult(times, r, q, surv, np.where(surv > 0, se, 0.0))


def logrank(y, delta, group):
    """Two-sample log-rank test. group is 0/1. Returns (z, chi-square, p-value); z > 0 means group 1 has more events than expected."""
    y, delta, group = np.asarray(y, float), np.asarray(delta, int), np.asarray(group, int)
    obs_minus_exp, var = 0.0, 0.0
    for t in np.unique(y[delta == 1]):
        at_risk = y >= t
        r, r1 = at_risk.sum(), (at_risk & (group == 1)).sum()
        ev = (y == t) & (delta == 1)
        q, q1 = ev.sum(), (ev & (group == 1)).sum()
        obs_minus_exp += q1 - q * r1 / r                       # observed minus hypergeometric mean
        if r > 1:
            var += q * (r1 / r) * (1 - r1 / r) * (r - q) / (r - 1)
    z = obs_minus_exp / np.sqrt(var)
    return float(z), float(z ** 2), float(stats.chi2.sf(z ** 2, 1))


def logrank_permutation_p(y, delta, group, n_perm: int, rng: np.random.Generator) -> float:
    """Permutation p-value: shuffle the group labels and recompute |z|."""
    z_obs = abs(logrank(y, delta, group)[0])
    group = np.asarray(group)
    hits = sum(abs(logrank(y, delta, rng.permutation(group))[0]) >= z_obs - 1e-12 for _ in range(n_perm))
    return (1 + hits) / (n_perm + 1)


# ---------------------------------------------------------------- Cox proportional hazards

def _sorted_risk_sets(y):
    order = np.argsort(y, kind="stable")
    ys = y[order]
    return order, np.searchsorted(ys, ys, side="left")        # first sorted position with the same time


def cox_loglik(beta, X, y, delta, grad: bool = False, hess: bool = False):
    """Log partial likelihood with Breslow ties: sum over events of x_i b - log(sum over y_j >= y_i of exp(x_j b)).

    Returns the log-likelihood, and with grad / hess also its gradient and Hessian.
    """
    X, y, delta = np.asarray(X, float), np.asarray(y, float), np.asarray(delta, int)
    order, first = _sorted_risk_sets(y)
    Xs, ds = X[order], delta[order]
    eta = Xs @ beta
    m = eta.max()
    w = np.exp(eta - m)                                         # shifted by max for stability; cancels in every ratio
    S0 = np.cumsum(w[::-1])[::-1][first]                        # risk-set sums at each subject's time
    ev = ds == 1
    ll = float(np.sum(eta[ev] - m - np.log(S0[ev])))
    out = [ll]
    if grad or hess:
        S1 = np.cumsum((w[:, None] * Xs)[::-1], axis=0)[::-1][first]
        xbar = S1 / S0[:, None]
        if grad:
            out.append((Xs[ev] - xbar[ev]).sum(axis=0))
        if hess:
            outer = (w[:, None, None] * Xs[:, :, None] * Xs[:, None, :])
            S2 = np.cumsum(outer[::-1], axis=0)[::-1][first]
            H = -(S2[ev] / S0[ev, None, None] - xbar[ev, :, None] * xbar[ev, None, :]).sum(axis=0)
            out.append(H)
    return out[0] if len(out) == 1 else tuple(out)


@dataclass
class CoxFit:
    beta: np.ndarray
    cov: np.ndarray            # inverse of the observed information
    loglik: float
    loglik_null: float         # partial log-likelihood at beta = 0
    n_iter: int

    @property
    def se(self) -> np.ndarray:
        return np.sqrt(np.diag(self.cov))

    @property
    def z(self) -> np.ndarray:
        return self.beta / self.se

    @property
    def p(self) -> np.ndarray:
        return 2 * stats.norm.sf(np.abs(self.z))

    @property
    def lr_stat(self) -> float:
        return 2 * (self.loglik - self.loglik_null)


def newton_maximize(fun, p: int, max_iter: int = 50, tol: float = 1e-10):
    """Newton's method with step halving. fun(beta) -> (loglik, gradient, Hessian). Returns (beta, loglik, Hessian, n_iter)."""
    beta = np.zeros(p)
    ll, g, H = fun(beta)
    for it in range(1, max_iter + 1):
        step = np.linalg.solve(-H, g)
        t = 1.0
        while True:
            ll_new = fun(beta + t * step)[0]
            if ll_new >= ll - 1e-12 or t < 1e-8:
                break
            t /= 2
        beta = beta + t * step
        ll_old, (ll, g, H) = ll, fun(beta)
        if abs(ll - ll_old) < tol and np.max(np.abs(g)) < 1e-6:
            break
    return beta, ll, H, it


def fit_cox(X, y, delta, max_iter: int = 50) -> CoxFit:
    """Maximum partial likelihood by Newton's method; standard errors from the inverse Hessian."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    fun = lambda b: cox_loglik(b, X, y, delta, grad=True, hess=True)
    beta, ll, H, it = newton_maximize(fun, X.shape[1], max_iter)
    return CoxFit(beta, np.linalg.inv(-H), ll, cox_loglik(np.zeros(X.shape[1]), X, y, delta), it)


def cox_score_test(X, y, delta) -> float:
    """Score (Rao) chi-square at beta = 0: U' I^-1 U. For one binary covariate and no tied times it is the log-rank chi-square."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    _, U, H = cox_loglik(np.zeros(X.shape[1]), X, y, delta, grad=True, hess=True)
    return float(U @ np.linalg.solve(-H, U))


def breslow_baseline(beta, X, y, delta):
    """Breslow estimate of the baseline cumulative hazard H0 at the distinct event times: sum of d_k / sum_risk exp(x b)."""
    X, y, delta = np.asarray(X, float), np.asarray(y, float), np.asarray(delta, int)
    risk = np.exp(X @ beta)
    times = np.unique(y[delta == 1])
    d = np.array([((y == t) & (delta == 1)).sum() for t in times], float)
    denom = np.array([risk[y >= t].sum() for t in times])
    return times, np.cumsum(d / denom)


def predict_survival(beta, times, H0, x, t_grid) -> np.ndarray:
    """S(t | x) = exp(-H0(t) exp(x b)) on t_grid, with H0 a step function from breslow_baseline."""
    idx = np.searchsorted(times, np.asarray(t_grid, float), side="right") - 1
    H = np.where(idx >= 0, H0[np.maximum(idx, 0)], 0.0)
    return np.exp(-H * np.exp(np.asarray(x, float) @ beta))


# ---------------------------------------------------------------- shrinkage and the C-index

def _soft(v, thr):
    return np.sign(v) * np.maximum(np.abs(v) - thr, 0.0)


def fit_cox_penalized(X, y, delta, lam: float, alpha: float = 1.0, beta0=None, max_iter: int = 500, tol: float = 1e-8):
    """Elastic-net Cox by proximal gradient with backtracking. alpha = 1 is the lasso, alpha = 0 is ridge.

    Minimizes  -loglik / n  +  lam (alpha ||b||_1 + (1 - alpha) ||b||_2^2 / 2).
    """
    X = np.asarray(X, float)
    n, p = X.shape
    beta = np.zeros(p) if beta0 is None else np.array(beta0, float)
    smooth = lambda b: (-cox_loglik(b, X, y, delta) / n + lam * (1 - alpha) * 0.5 * b @ b)
    t = 1.0
    for _ in range(max_iter):
        ll, g = cox_loglik(beta, X, y, delta, grad=True)
        grad = -g / n + lam * (1 - alpha) * beta
        f0 = smooth(beta)
        while True:                                   # backtrack until the quadratic upper bound holds
            new = _soft(beta - t * grad, t * lam * alpha)
            d = new - beta
            if smooth(new) <= f0 + grad @ d + d @ d / (2 * t) + 1e-14 or t < 1e-10:
                break
            t /= 2
        beta = new
        if np.max(np.abs(d)) < tol:
            break
        t = min(t * 1.5, 10.0)
    return beta


def cv_penalized_cox(X, y, delta, lams, n_folds: int, rng: np.random.Generator, alpha: float = 1.0) -> np.ndarray:
    """Cross-validated partial log-likelihood per subject for each lambda (larger is better).

    Each fold k contributes loglik(beta_-k; all data) - loglik(beta_-k; training data), so every fold's
    risk sets stay intact; this is the cross-validated likelihood of Verweij and van Houwelingen (1993).
    """
    X, y, delta = np.asarray(X, float), np.asarray(y, float), np.asarray(delta, int)
    folds = rng.permutation(len(y)) % n_folds
    scores = np.zeros(len(lams))
    for k in range(n_folds):
        tr = folds != k
        beta = np.zeros(X.shape[1])
        for i, lam in enumerate(lams):                 # lams from large to small: warm starts
            beta = fit_cox_penalized(X[tr], y[tr], delta[tr], lam, alpha, beta0=beta)
            scores[i] += cox_loglik(beta, X, y, delta) - cox_loglik(beta, X[tr], y[tr], delta[tr])
    return scores / len(y)


def harrell_c(time, event, risk) -> float:
    """Harrell's concordance index. A pair (i, j) is comparable when time_i < time_j and i had the event;
    it is concordant when i has the higher risk score; ties in the score count one half."""
    time, event, risk = np.asarray(time, float), np.asarray(event, int), np.asarray(risk, float)
    comparable = (time[:, None] < time[None, :]) & (event[:, None] == 1)
    higher = risk[:, None] > risk[None, :]
    equal = risk[:, None] == risk[None, :]
    return float(((higher & comparable).sum() + 0.5 * (equal & comparable).sum()) / comparable.sum())


def risk_groups(score, n_groups: int = 3) -> np.ndarray:
    """Group index 0..n_groups-1 by quantile of the risk score (n_groups - 1 is the highest risk)."""
    edges = np.quantile(score, np.linspace(0, 1, n_groups + 1)[1:-1])
    return np.searchsorted(edges, score, side="right")


# ---------------------------------------------------------------- counting-process layout, PH checks, trees

def counting_process_rows(subjects):
    """Turn subjects with covariates that change over time into (start, stop] rows.

    subjects: list of dicts with keys id, time (end of follow-up), event (0/1), x0 (value at time 0, a float) and
    changes (a list of (time, new value) with increasing times inside (0, time)).
    Returns arrays (id, start, stop, event, x); the event flag sits only on each subject's last row.
    """
    ids, starts, stops, events, xs = [], [], [], [], []
    for s in subjects:
        cuts = [0.0] + [t for t, _ in s["changes"]] + [s["time"]]
        values = [s["x0"]] + [v for _, v in s["changes"]]
        for j, v in enumerate(values):
            ids.append(s["id"]); starts.append(cuts[j]); stops.append(cuts[j + 1]); xs.append(v)
            events.append(int(s["event"]) if j == len(values) - 1 else 0)
    return np.array(ids), np.array(starts), np.array(stops), np.array(events), np.array(xs)


def cox_loglik_counting(beta, X, start, stop, event, grad: bool = True, hess: bool = True):
    """Cox log partial likelihood for (start, stop] rows: the risk set at an event time t holds the rows with start < t <= stop."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    eta = X @ beta
    ll, g, H = 0.0, np.zeros(X.shape[1]), np.zeros((X.shape[1],) * 2)
    for t in np.unique(stop[event == 1]):
        at_risk = (start < t) & (stop >= t)
        w = np.exp(eta[at_risk])
        S0, S1 = w.sum(), w @ X[at_risk]
        S2 = (X[at_risk] * w[:, None]).T @ X[at_risk]
        for i in np.flatnonzero((stop == t) & (event == 1)):
            ll += eta[i] - np.log(S0)
            g += X[i] - S1 / S0
            H -= S2 / S0 - np.outer(S1 / S0, S1 / S0)
    return ll, g, H


def expand_at_event_times(x, y, delta):
    """Split every subject's follow-up at each distinct event time, to make x * log(t) a legitimate time-dependent covariate.

    Returns (X_rows, start, stop, event) with two columns, x and x * log(stop).
    """
    x, y, delta = np.asarray(x, float), np.asarray(y, float), np.asarray(delta, int)
    cuts = np.r_[0.0, np.unique(y[delta == 1])]
    rows_x, start, stop, event = [], [], [], []
    for i in range(len(y)):
        for a, b in zip(cuts[:-1], cuts[1:]):
            if a >= y[i]:
                break
            end = min(b, y[i])
            rows_x.append((x[i], x[i] * np.log(end)))
            start.append(a); stop.append(end)
            event.append(int(delta[i] == 1 and end == y[i]))
    return np.array(rows_x), np.array(start), np.array(stop), np.array(event)


def fit_cox_counting(X, start, stop, event):
    """Newton fit of the counting-process Cox model. Returns (beta, standard errors, log-likelihood)."""
    X = np.asarray(X, float)
    X = X[:, None] if X.ndim == 1 else X
    beta, ll, H, _ = newton_maximize(lambda b: cox_loglik_counting(b, X, start, stop, event), X.shape[1])
    return beta, np.sqrt(np.diag(np.linalg.inv(-H))), ll


def cox_loglik_interaction(beta, x, y, delta):
    """Log partial likelihood for the time-dependent covariates (x, x log t): beta = (b, c), so the log hazard ratio
    of x at time t is b + c log t. The covariates are evaluated at each event time for everyone still at risk, which
    is what splitting every subject at every event time gives (see expand_at_event_times), without building the rows."""
    x, y, delta = np.asarray(x, float), np.asarray(y, float), np.asarray(delta, int)
    ll, g, H = 0.0, np.zeros(2), np.zeros((2, 2))
    for t in np.unique(y[delta == 1]):
        at_risk = y >= t
        Z = np.column_stack([x[at_risk], x[at_risk] * np.log(t)])
        w = np.exp(Z @ beta)
        S0, S1 = w.sum(), w @ Z
        S2 = (Z * w[:, None]).T @ Z
        for i in np.flatnonzero((y == t) & (delta == 1)):
            z = np.array([x[i], x[i] * np.log(t)])
            ll += z @ beta - np.log(S0)
            g += z - S1 / S0
            H -= S2 / S0 - np.outer(S1 / S0, S1 / S0)
    return ll, g, H


def ph_time_interaction_test(x, y, delta):
    """Fit log HR(t) = b + c log t. Returns (b, c, se_b, se_c, p-value for c = 0); c far from 0 means proportional hazards fails."""
    beta, ll, H, _ = newton_maximize(lambda b: cox_loglik_interaction(b, x, y, delta), 2)
    se = np.sqrt(np.diag(np.linalg.inv(-H)))
    return float(beta[0]), float(beta[1]), float(se[0]), float(se[1]), float(2 * stats.norm.sf(abs(beta[1] / se[1])))


def best_logrank_split(x, y, delta, min_leaf: int = 20):
    """The cut point of one feature that maximizes the log-rank chi-square between the two sides (a survival-tree split).

    Returns (cut, chi-square); a subject goes left when x <= cut.
    """
    x = np.asarray(x, float)
    best = (None, -np.inf)
    for c in np.unique(x)[:-1]:
        left = x <= c
        if left.sum() < min_leaf or (~left).sum() < min_leaf:
            continue
        chi2 = logrank(y, delta, (~left).astype(int))[1]
        if chi2 > best[1]:
            best = (float(c), chi2)
    return best


# ---------------------------------------------------------------- synthetic studies

def simulate_clinic(n: int, rng: np.random.Generator):
    """A synthetic treatment study with a confounder.

    Women tend to have lower stage; the hazard depends on stage, age and treatment but NOT on sex.
    Times are Weibull (shape 1.3) in months, with random drop-out and administrative censoring at 60 months.
    Returns a dict of arrays: y, delta, sex (1 = female), stage (0, 1, 2), age (years), treat (0/1).
    """
    sex = rng.integers(0, 2, n)
    stage = np.where(sex == 1, rng.choice(3, n, p=[0.55, 0.30, 0.15]), rng.choice(3, n, p=[0.20, 0.35, 0.45]))
    age = rng.normal(60, 10, n)
    treat = rng.integers(0, 2, n)
    lin = 0.7 * stage + 0.03 * (age - 60) - 0.5 * treat
    U = rng.uniform(size=n)
    T = 30.0 * (-np.log(U) * np.exp(-lin)) ** (1 / 1.3)
    C = np.minimum(rng.exponential(120.0, n), 60.0)
    return {"y": np.minimum(T, C), "delta": (T <= C).astype(int), "sex": sex, "stage": stage, "age": age, "treat": treat}


def simulate_call_centre(n: int, rng: np.random.Generator, censor_at: float = 1000.0):
    """Wait times in seconds from a Cox model with a Weibull baseline, censored at censor_at.

    Covariates: operators (1-5), centre (0/1/2 dummies in the design), busy_hour (0/1).
    h(t | x) = (k/s)(t/s)^(k-1) exp(x b); inverse transform T = s (-log(U) exp(-x b))^(1/k).
    Returns (dict of arrays, design matrix X, true beta, the true shape and scale).
    """
    operators = rng.integers(1, 6, n)
    centre = rng.integers(0, 3, n)
    busy = rng.integers(0, 2, n)
    X = np.column_stack([operators - 3, centre == 1, centre == 2, busy]).astype(float)
    beta = np.array([0.35, -0.40, 0.25, -0.55])
    k, s = 1.4, 700.0
    T = s * (-np.log(rng.uniform(size=n)) * np.exp(-(X @ beta))) ** (1 / k)
    y = np.minimum(T, censor_at)
    return {"y": y, "delta": (T <= censor_at).astype(int), "operators": operators, "centre": centre, "busy": busy}, X, beta, (k, s)
