"""Reliability engineering for ML services: SLOs and error budgets, burn-rate alerting,
quality SLIs with delayed labels, fallback chains under a deadline, and chaos experiments
that remove features."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

MINUTES_PER_DAY = 1440


# ---------------------------------------------------------------- traffic with incidents
@dataclass
class Incident:
    start_min: int
    duration_min: int
    error_rate: float
    name: str


def make_traffic(days: int = 30, rate_per_min: float = 200.0, base_error: float = 0.0004,
                 incidents: list[Incident] | None = None, blips: int = 40,
                 seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Requests and failed requests per minute. Besides the listed incidents there are
    `blips`: one- or two-minute spikes to a 3% error rate that fix themselves."""
    rng = np.random.default_rng(seed)
    n = days * MINUTES_PER_DAY
    total = rng.poisson(rate_per_min, n)
    p = np.full(n, base_error)
    for start in rng.integers(0, n - 2, blips):
        p[start:start + rng.integers(1, 3)] = 0.03
    for inc in incidents or []:
        p[inc.start_min:inc.start_min + inc.duration_min] = inc.error_rate
    bad = rng.binomial(total, p)
    return total, bad


def error_budget(total: np.ndarray, bad: np.ndarray, slo: float) -> dict:
    """How much of the period's error budget (1 - slo) the failures used."""
    allowed = (1 - slo) * total.sum()
    return {"requests": int(total.sum()), "allowed_failures": int(allowed),
            "failures": int(bad.sum()), "budget_used": round(float(bad.sum() / allowed), 3)}


# ---------------------------------------------------------------- alerting
def burn_rate(total: np.ndarray, bad: np.ndarray, window_min: int, slo: float) -> np.ndarray:
    """Error ratio over the trailing window divided by the budgeted ratio (1 - slo).
    A burn rate of 1 uses exactly the whole budget over the SLO period."""
    ct, cb = np.concatenate([[0], np.cumsum(total)]), np.concatenate([[0], np.cumsum(bad)])
    end = np.arange(1, len(total) + 1)
    start = np.maximum(0, end - window_min)
    t, b = ct[end] - ct[start], cb[end] - cb[start]
    return np.divide(b, t, out=np.zeros(len(t)), where=t > 0) / (1 - slo)


def threshold_alert(total, bad, slo: float, window_min: int = 5) -> np.ndarray:
    """The naive rule: fire whenever the last few minutes are worse than the SLO."""
    return burn_rate(total, bad, window_min, slo) > 1.0


def multiwindow_alert(total, bad, slo: float,
                      rules=((60, 5, 14.4), (360, 30, 6.0))) -> np.ndarray:
    """Multiwindow, multi-burn-rate paging: fire when both the long window and its short
    companion burn faster than the factor. The long window makes it significant, the short
    one makes it stop soon after the problem does."""
    fire = np.zeros(len(total), bool)
    for long_w, short_w, factor in rules:
        fire |= (burn_rate(total, bad, long_w, slo) > factor) & (burn_rate(total, bad, short_w, slo) > factor)
    return fire


def alert_episodes(fire: np.ndarray, merge_gap_min: int = 30) -> list[tuple[int, int]]:
    """Turn per-minute firing into pages: runs of firing minutes, merged when close."""
    idx = np.flatnonzero(fire)
    if len(idx) == 0:
        return []
    episodes, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > merge_gap_min:
            episodes.append((int(start), int(prev)))
            start = i
        prev = i
    episodes.append((int(start), int(prev)))
    return episodes


def evaluate_alerts(fire: np.ndarray, incidents: list[Incident]) -> dict:
    """Pages raised, how many matched no incident, and the minutes to detect each incident."""
    eps = alert_episodes(fire)
    def hits(e, inc):
        return e[0] <= inc.start_min + inc.duration_min and e[1] >= inc.start_min
    false_pages = sum(not any(hits(e, inc) for inc in incidents) for e in eps)
    detect = {}
    for inc in incidents:
        f = np.flatnonzero(fire[inc.start_min:inc.start_min + inc.duration_min])
        detect[inc.name] = int(f[0]) if len(f) else None
    return {"pages": len(eps), "false_pages": false_pages, "minutes_to_detect": detect}


# ---------------------------------------------------------------- quality SLI with delayed labels
def quality_signals(days: int = 60, per_day: int = 2000, drop_day: int = 40,
                    acc_before: float = 0.90, acc_after: float = 0.82, shift: float = 0.06,
                    seed: int = 2) -> dict[str, np.ndarray]:
    """Daily correctness of a classifier and its mean predicted score. From `drop_day` the
    world changes: accuracy falls and the scores the model outputs move by `shift`."""
    rng = np.random.default_rng(seed)
    day = np.arange(days)
    acc = np.where(day >= drop_day, acc_after, acc_before)
    correct = rng.binomial(per_day, acc) / per_day
    score_mean = 0.30 + np.where(day >= drop_day, shift, 0.0) + rng.normal(0, 0.01, days)
    return {"day": day, "correct": correct, "score_mean": score_mean}


def detect_day(values: np.ndarray, baseline_days: int, k: float, direction: int,
               available_from: np.ndarray | None = None) -> np.ndarray:
    """Day on which each day's value is first *seen* beyond k baseline standard deviations
    (direction -1: below, +1: above). `available_from[d]` is the day day d's value is known."""
    mu, sd = values[:baseline_days].mean(), values[:baseline_days].std(ddof=1)
    z = (values - mu) / sd * direction
    seen = np.arange(len(values)) if available_from is None else available_from
    flagged = np.flatnonzero((z > k) & (np.arange(len(values)) >= baseline_days))
    return seen[flagged]


# ---------------------------------------------------------------- fallback chains
@dataclass
class Tier:
    name: str
    median_ms: float
    sigma: float          # spread of log latency
    fail: float           # probability the call errors
    quality: float        # e.g. accuracy of its answers


def serve_with_fallbacks(tiers: list[Tier], timeouts_ms: list[float], deadline_ms: float,
                         n: int = 100_000, seed: int = 2) -> dict:
    """Try each tier in order; a tier is abandoned on error or when its timeout passes, and
    the time spent counts against the request's deadline. Returns availability (answered
    within the deadline), p50/p99 latency of answered requests, mean quality and the share
    answered by each tier."""
    rng = np.random.default_rng(seed)
    elapsed = np.zeros(n)
    answered_by = np.full(n, -1)
    for i, (tier, timeout) in enumerate(zip(tiers, timeouts_ms)):
        todo = answered_by == -1
        lat = tier.median_ms * np.exp(tier.sigma * rng.standard_normal(n))
        ok = rng.random(n) >= tier.fail
        budget = np.minimum(timeout, deadline_ms - elapsed)
        success = todo & ok & (lat <= budget) & (budget > 0)
        failed_fast = todo & ~ok                              # an error returns after ~1/5 of the latency
        spent = np.where(success, lat, np.where(failed_fast, np.minimum(lat / 5, budget), budget))
        elapsed = np.where(todo, elapsed + np.maximum(spent, 0), elapsed)
        answered_by[success] = i
    done = answered_by >= 0
    q = np.array([t.quality for t in tiers])
    return {"availability": round(float(done.mean()), 5),
            "p50_ms": round(float(np.percentile(elapsed[done], 50)), 1),
            "p99_ms": round(float(np.percentile(elapsed[done], 99)), 1),
            "quality": round(float(q[answered_by[done]].mean() * done.mean()), 4),
            "share": {t.name: round(float((answered_by == i).mean()), 4) for i, t in enumerate(tiers)}}


# ---------------------------------------------------------------- chaos: a feature group goes missing
def make_credit_data(n: int = 20_000, seed: int = 3) -> tuple[np.ndarray, np.ndarray]:
    """Six features; columns 3 and 4 come from a separate feature service (bureau data)."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 6))
    x[:, 3:5] += 3.0                                        # bureau scores: positive, mean 3
    logit = (-1.5 + 0.8 * x[:, 0] - 0.6 * x[:, 1] + 0.3 * x[:, 2]
             + 1.2 * (x[:, 3] - 3) + 0.9 * (x[:, 4] - 3))
    y = (rng.random(n) < 1 / (1 + np.exp(-logit))).astype(int)
    return x, y


class GuardedScorer:
    """A primary model and a fallback trained without the remote feature group. Requests
    whose remote features are missing go to the fallback instead of being scored on a
    default fill."""

    def __init__(self, remote_cols: list[int]):
        self.remote = remote_cols
        self.primary = LogisticRegression(max_iter=1000)
        self.fallback = LogisticRegression(max_iter=1000)

    def fit(self, x, y):
        self.primary.fit(x, y)
        self.fallback.fit(np.delete(x, self.remote, axis=1), y)
        return self

    def score(self, x, guard: bool = True) -> tuple[np.ndarray, np.ndarray]:
        """Scores, and a flag per request saying the fallback answered."""
        missing = np.isnan(x[:, self.remote]).any(axis=1)
        if not guard:
            return self.primary.predict_proba(np.nan_to_num(x, nan=0.0))[:, 1], np.zeros(len(x), bool)
        s = np.empty(len(x))
        if (~missing).any():
            s[~missing] = self.primary.predict_proba(x[~missing])[:, 1]
        if missing.any():
            s[missing] = self.fallback.predict_proba(np.delete(x[missing], self.remote, axis=1))[:, 1]
        return s, missing


def inject_outage(x: np.ndarray, cols: list[int], share: float, seed: int = 4) -> np.ndarray:
    """Chaos: the feature service fails for `share` of requests; their remote columns are NaN."""
    rng = np.random.default_rng(seed)
    out = x.copy()
    hit = rng.random(len(x)) < share
    out[np.ix_(hit, cols)] = np.nan
    return out


def auc(y: np.ndarray, s: np.ndarray) -> float:
    return round(float(roc_auc_score(y, s)), 3)
