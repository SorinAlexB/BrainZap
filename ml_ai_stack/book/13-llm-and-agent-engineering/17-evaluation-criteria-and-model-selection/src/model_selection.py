"""Choosing a model: hard constraints, the Pareto front, probabilities for thresholds, and silent API drift
(chapter 13.17, Steps 3 and 4)."""
from __future__ import annotations

import random
import sys
from dataclasses import dataclass
from itertools import product
from pathlib import Path

import numpy as np

_EV = Path(__file__).resolve().parents[2] / "13-evaluating-agents" / "src"
if str(_EV) not in sys.path:
    sys.path.append(str(_EV))
from llm_evals import paired_bootstrap_diff  # noqa: E402


@dataclass(frozen=True)
class ModelCard:
    name: str
    quality: float            # eval score on your task, higher is better
    cost: float               # dollars per 1,000 requests, lower is better
    latency: float            # seconds at p95, lower is better
    commercial_use: bool
    open_weights: bool
    context: int
    on_prem: bool
    outputs_may_train_others: bool = True


def make_catalogue(seed: int = 0) -> list[ModelCard]:
    """Twelve invented models: a rough size/quality/cost trade-off with scatter, and varied licences."""
    rng = random.Random(seed)
    cards = []
    for i in range(12):
        size = i / 11
        quality = 0.45 + 0.45 * size ** 0.6 + rng.gauss(0, 0.07)
        cost = 0.4 + 14 * size ** 1.5 * rng.uniform(0.4, 1.8)
        latency = 0.5 + 4.5 * size * rng.uniform(0.5, 1.5)
        cards.append(ModelCard(f"model-{chr(65 + i)}", round(min(quality, 0.97), 3), round(cost, 2), round(latency, 2),
                               commercial_use=rng.random() < 0.7, open_weights=rng.random() < 0.5,
                               context=rng.choice([8_000, 32_000, 128_000]), on_prem=False, outputs_may_train_others=rng.random() < 0.6))
    return [c if not c.open_weights else ModelCard(**{**c.__dict__, "on_prem": True}) for c in cards]


def filter_hard(models: list[ModelCard], *, commercial: bool = True, min_context: int = 0, need_on_prem: bool = False,
                outputs_train_others: bool = False) -> list[ModelCard]:
    """Drop every model that violates a hard attribute: one you cannot change (licence, deployment, window)."""
    return [m for m in models if (m.commercial_use or not commercial) and m.context >= min_context
            and (m.on_prem or not need_on_prem) and (m.outputs_may_train_others or not outputs_train_others)]


def dominates(a: ModelCard, b: ModelCard) -> bool:
    """a is at least as good as b on quality, cost and latency, and strictly better on at least one."""
    ge = a.quality >= b.quality and a.cost <= b.cost and a.latency <= b.latency
    gt = a.quality > b.quality or a.cost < b.cost or a.latency < b.latency
    return ge and gt


def pareto_front(models: list[ModelCard]) -> list[ModelCard]:
    """Models not dominated by any other: the only ones worth considering when all three attributes matter."""
    return [m for m in models if not any(dominates(o, m) for o in models if o is not m)]


def pareto_front_bruteforce(models: list[ModelCard]) -> list[ModelCard]:
    """The same by checking, for every model, all other models and the strict definition."""
    front = []
    for m in models:
        beaten = False
        for o in models:
            if o is m:
                continue
            if o.quality >= m.quality and o.cost <= m.cost and o.latency <= m.latency and (
                    o.quality > m.quality or o.cost < m.cost or o.latency < m.latency):
                beaten = True
                break
        if not beaten:
            front.append(m)
    return front


def best_under_budget(models: list[ModelCard], max_cost: float, max_latency: float) -> ModelCard | None:
    """Soft attributes are traded off: the highest-quality model within a cost and latency budget."""
    ok = [m for m in models if m.cost <= max_cost and m.latency <= max_latency]
    return max(ok, key=lambda m: m.quality) if ok else None


# ------------------------------------------------------------------ why probabilities matter

def simulate_classifier(n: int = 4000, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """A calibrated scorer for a positive class with 20 percent prevalence: (probabilities, true labels)."""
    rng = np.random.default_rng(seed)
    z = rng.normal(0, 2.6, n) - 1.4
    p = 1 / (1 + np.exp(-z))
    return p, (rng.random(n) < p).astype(int)


def threshold_for_precision(p: np.ndarray, y: np.ndarray, target: float) -> tuple[float, float, float]:
    """Smallest threshold whose precision on the positives it selects is at least `target`, with that precision and
    the recall. Only possible when the model returns scores."""
    for t in np.linspace(0.05, 0.99, 95):
        sel = p >= t
        if sel.sum() >= 20 and y[sel].mean() >= target:
            return float(t), float(y[sel].mean()), float(y[sel].sum() / y.sum())
    return float("nan"), float("nan"), float("nan")


def hard_label_operating_point(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Precision and recall of the single label the API returns (the argmax, i.e. threshold 0.5)."""
    sel = p >= 0.5
    return float(y[sel].mean()), float(y[sel].sum() / y.sum())


# ------------------------------------------------------------------ silent API drift

def monthly_eval(month: int, change_month: int, n: int = 1000, base_acc: float = 0.82, drop: float = 0.07, seed: int = 0
                 ) -> np.ndarray:
    """Per-item correctness (0/1) of a 'model behind a stable name' on the fixed eval set in a given month. After
    `change_month` its behaviour changes: it is wrong on an extra share `drop` of the items it used to get right."""
    rng = np.random.default_rng(seed)
    knows = rng.random(n) < base_acc                                  # fixed: the same items every month
    flaky = rng.random(n) < drop / base_acc                           # the items that break after the change
    out = knows.copy()
    if month >= change_month:
        out = knows & ~flaky
    noise = np.random.default_rng(seed * 1000 + month).random(n) < 0.01   # tiny sampling noise month to month
    return np.where(noise, 1 - out, out).astype(int)


def drift_report(change_month: int = 7, months: int = 12, n: int = 1000, seed: int = 0) -> list[dict]:
    """Compare each month with month 0 on the same items, with the paired bootstrap interval of the difference."""
    ref = monthly_eval(0, change_month, n, seed=seed)
    rows = []
    for m in range(1, months + 1):
        cur = monthly_eval(m, change_month, n, seed=seed)
        d, lo, hi = paired_bootstrap_diff(cur, ref, n_boot=2000, seed=m)
        rows.append({"month": m, "diff": d, "lo": lo, "hi": hi, "flag": hi < 0})
    return rows
