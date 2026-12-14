"""A model test suite that names what broke: named datasets, computational assertions, stability and churn (chapter 14.9, step 11)."""
from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Callable

import numpy as np
import pandas as pd


@dataclass
class Case:
    """One named dataset and the lowest accuracy the model may have on it.

    `name` is what the report prints: `base_case` is a fixed, representative set with a loose bound (failing it
    means a bug or misuse, not a small regression); every other case isolates one oddity (`missing_values`,
    `extreme_values`, `unseen_category`) or one slice of recent production data.
    """
    name: str
    X: pd.DataFrame
    y: np.ndarray
    min_accuracy: float


def run_suite(predict: Callable[[pd.DataFrame], np.ndarray], cases: list[Case]) -> list[dict[str, Any]]:
    """Score every case; an exception is reported as ERROR with its message, never raised."""
    report = []
    for c in cases:
        try:
            acc = float(np.mean(np.asarray(predict(c.X)) == c.y))
            report.append({"dataset": c.name, "status": "pass" if acc >= c.min_accuracy else "FAIL",
                           "accuracy": round(acc, 3), "bound": c.min_accuracy})
        except Exception as exc:
            report.append({"dataset": c.name, "status": "ERROR", "accuracy": None, "bound": c.min_accuracy,
                           "detail": f"{type(exc).__name__}: {str(exc)[:60]}"})
    return report


def failing_datasets(report: list[dict[str, Any]]) -> list[str]:
    return [r["dataset"] for r in report if r["status"] != "pass"]


def latency_check(predict: Callable[[Any], Any], rows: list[Any], mean_bound_ms: float, tail_bound_ms: float,
                  max_tail_share: float) -> dict[str, Any]:
    """Computational assertions on single-row calls: the mean latency stays under `mean_bound_ms`, and at most
    `max_tail_share` of calls exceed `tail_bound_ms` (a percentile-style rule: 5% above the bound means p95 is at it).
    Timings vary between machines and runs, so set generous bounds and treat a failure as a prompt to look."""
    times = []
    for r in rows:
        t0 = time.perf_counter()
        predict(r)
        times.append((time.perf_counter() - t0) * 1000.0)
    t = np.array(times)
    share = float((t > tail_bound_ms).mean())
    return {"mean_ms": float(t.mean()), "p95_ms": float(np.percentile(t, 95)), "tail_share": share,
            "ok": bool(t.mean() <= mean_bound_ms and share <= max_tail_share)}


def max_output_change(predict_proba: Callable[[np.ndarray], np.ndarray], X: np.ndarray, epsilon: float,
                      seed: int = 0) -> float:
    """Stability test: scale each numeric column's standard deviation by `epsilon`, add that much random
    noise to every input, and return the largest change of the predicted probability of class 1."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=X.shape) * epsilon * X.std(axis=0)
    return float(np.abs(predict_proba(X + noise)[:, 1] - predict_proba(X)[:, 1]).max())


def prediction_churn(make_model: Callable[[], Any], X: np.ndarray, y: np.ndarray, X_test: np.ndarray,
                     n_pairs: int = 8, seed: int = 0) -> float:
    """Mean share of test predictions that differ between two models trained on two bootstrap resamples of the
    same training set ("prediction churn": what a retrain does to individual decisions, even if accuracy is the same)."""
    rng = np.random.default_rng(seed)
    flips = []
    for _ in range(n_pairs):
        preds = []
        for _ in range(2):
            idx = rng.integers(0, len(y), len(y))
            preds.append(make_model().fit(X[idx], y[idx]).predict(X_test))
        flips.append(np.mean(preds[0] != preds[1]))
    return float(np.mean(flips))


def single_row_ms(model: Any, X: np.ndarray, repeats: int = 50) -> float:
    """Mean wall-clock milliseconds to score one row (varies by machine)."""
    t0 = time.perf_counter()
    for i in range(repeats):
        model.predict(X[i % len(X)][None, :])
    return (time.perf_counter() - t0) * 1000.0 / repeats
