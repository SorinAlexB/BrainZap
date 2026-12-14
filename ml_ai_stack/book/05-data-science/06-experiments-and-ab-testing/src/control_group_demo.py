"""Why a concurrent control beats a before/after comparison, and checking a proxy metric (chapter 5.6 extension)."""
from __future__ import annotations

import numpy as np


def simulate_launch(n_days: int = 28, launch_day: int = 14, users_per_day: int = 2000,
                    base_rate: float = 0.10, trend_per_day: float = 0.002, effect: float = 0.01, seed: int = 0):
    """Daily conversion counts for a feature launched on `launch_day`.

    The baseline rate drifts upward by `trend_per_day` (a seasonal ramp-up). Two designs run on the same days:
    * before/after: everybody gets the feature from `launch_day` on;
    * concurrent A/B: from `launch_day` on, a random half gets it and the other half is the control.
    Returns a dict of arrays.
    """
    rng = np.random.default_rng(seed)
    rate = base_rate + trend_per_day * np.arange(n_days)
    all_users = rng.binomial(users_per_day, rate + effect * (np.arange(n_days) >= launch_day))
    n_t = rng.binomial(users_per_day, 0.5, n_days)
    treated = rng.binomial(n_t, rate + effect)
    control = rng.binomial(users_per_day - n_t, rate)
    return {"rate": rate, "all_users": all_users, "treated": treated, "control": control,
            "n_treated": n_t, "n_control": users_per_day - n_t, "users_per_day": users_per_day,
            "launch_day": launch_day}


def before_after_estimate(sim: dict) -> float:
    """Mean daily conversion rate after launch minus before launch (everyone treated after)."""
    d, n = sim["launch_day"], sim["users_per_day"]
    r = sim["all_users"] / n
    return float(r[d:].mean() - r[:d].mean())


def concurrent_ab_estimate(sim: dict) -> tuple[float, float]:
    """Treated minus control conversion rate on the post-launch days, and its standard error."""
    d = sim["launch_day"]
    xt, nt = sim["treated"][d:].sum(), sim["n_treated"][d:].sum()
    xc, nc = sim["control"][d:].sum(), sim["n_control"][d:].sum()
    pt, pc = xt / nt, xc / nc
    se = np.sqrt(pt * (1 - pt) / nt + pc * (1 - pc) / nc)
    return float(pt - pc), float(se)


def proxy_validation(proxy: np.ndarray, outcome: np.ndarray, audited: np.ndarray) -> dict:
    """Compare a cheap proxy metric with the true outcome on the audited subset only.

    Returns the correlation and the regression slope of outcome on proxy within the subset.
    """
    p, o = np.asarray(proxy, float)[audited], np.asarray(outcome, float)[audited]
    slope = np.cov(p, o)[0, 1] / np.var(p, ddof=1)
    return {"n_audited": int(audited.sum()), "corr": float(np.corrcoef(p, o)[0, 1]), "slope": float(slope)}
