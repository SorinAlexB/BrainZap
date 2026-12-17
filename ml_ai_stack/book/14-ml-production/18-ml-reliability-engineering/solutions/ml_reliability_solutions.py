"""Solutions to the exercises of chapter 14.18 ML reliability engineering."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_reliability import Tier, serve_with_fallbacks  # noqa: E402


def allowed_bad_minutes(slo: float, days: float) -> float:
    """Exercise 1: minutes of total outage the error budget allows in the window."""
    return (1 - slo) * days * 24 * 60


def days_to_exhaust(burn: float, period_days: float = 30) -> float:
    """Exercise 1: days until a constant burn rate empties a full budget."""
    return period_days / burn


def budget_spent_before_alert(factor: float, window_h: float, period_days: float = 30) -> float:
    """Exercise 2: share of the budget a burn of exactly `factor` spends over the long window."""
    return factor * window_h / (period_days * 24)


def factor_for(budget_share: float, window_h: float, period_days: float = 30) -> float:
    """Exercise 2: the burn-rate factor that pages after `budget_share` is spent in `window_h`."""
    return budget_share * period_days * 24 / window_h


def chain_availability(fail_probs: list[float]) -> float:
    """Exercise 3: with independent tiers and no deadline, nobody answers with prob Π f."""
    return 1 - float(np.prod(fail_probs))


def best_timeout(tiers: list[Tier], candidates: list[float], deadline_ms: float,
                 p99_limit_ms: float, later_timeouts: list[float]) -> tuple[float, dict]:
    """Exercise 4: the primary timeout with the highest quality whose p99 meets the limit."""
    best = None
    for t in candidates:
        r = serve_with_fallbacks(tiers, [t] + later_timeouts, deadline_ms)
        if r["p99_ms"] <= p99_limit_ms and (best is None or r["quality"] > best[1]["quality"]):
            best = (t, r)
    return best


def drifting_batch(day: int, n: int = 4000, speed: float = 0.02, seed: int = 0):
    """Exercise 5: a task whose true weights rotate slowly with time (concept drift)."""
    rng = np.random.default_rng(seed + day)
    angle = speed * day
    x = rng.normal(size=(n, 2))
    w = np.array([np.cos(angle), np.sin(angle)]) * 2.0
    y = (rng.random(n) < 1 / (1 + np.exp(-(x @ w)))).astype(int)
    return x, y


def auc_by_model_age(ages: list[int], speed: float = 0.02) -> dict[int, float]:
    """Exercise 5: AUC of a model trained on day 0 when used `age` days later."""
    x0, y0 = drifting_batch(0, speed=speed)
    clf = LogisticRegression().fit(x0, y0)
    out = {}
    for a in ages:
        x, y = drifting_batch(a, speed=speed)
        out[a] = round(float(roc_auc_score(y, clf.predict_proba(x)[:, 1])), 3)
    return out


def max_model_age(aucs: dict[int, float], floor: float) -> int:
    """Exercise 5: the oldest tested age whose AUC still meets the floor: a model-age SLO."""
    ok = [a for a, v in sorted(aucs.items()) if v >= floor]
    return max(ok) if ok else 0
