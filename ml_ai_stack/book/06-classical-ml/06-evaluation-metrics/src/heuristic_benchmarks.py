"""Heuristic benchmarks (chapter 6.6): simple, explainable reference predictions a model must beat."""
from __future__ import annotations

import numpy as np
import pandas as pd


def make_trips(n: int = 6000, seed: int = 0) -> pd.DataFrame:
    """Taxi trips: fare = 2.5 per km plus 1.0 in zone B, noise 1.5. Distances are heavy-tailed (lognormal), so a few
    trips are far longer than most; a tree model cannot extrapolate beyond what it has seen."""
    rng = np.random.default_rng(seed)
    zone = rng.choice(["A", "B"], n, p=[0.55, 0.45])
    km = np.exp(rng.normal(1.8, 0.9, n))
    hour = rng.integers(0, 24, n)
    fare = 2.5 * km + 1.0 * (zone == "B") + rng.normal(0, 1.5, n)
    return pd.DataFrame({"zone": zone, "km": km, "hour": hour, "fare": fare})


def length_band(km_train, km) -> np.ndarray:
    """short / typical / very long, with edges at the training median and 98th percentile."""
    lo, hi = np.quantile(km_train, [0.5, 0.98])
    km = np.asarray(km)
    return np.where(km < lo, "short", np.where(km < hi, "typical", "very long"))


# ---- regression benchmarks (all take the training target, return a predictor)
def constant_benchmark(y_train, kind: str = "median"):
    value = float(np.median(y_train) if kind == "median" else np.mean(y_train))
    return lambda n: np.full(n, value)


def rate_per_unit_benchmark(unit_train, y_train):
    """fare per km: total target over total units, applied to new units."""
    rate = float(np.sum(y_train) / np.sum(unit_train))
    return lambda unit: rate * np.asarray(unit, dtype=float)


def lookup_mean_benchmark(keys_train: pd.DataFrame, y_train):
    """Mean target for each combination of two or more key columns; unseen combinations get the overall mean."""
    df = keys_train.copy()
    df["_y"] = np.asarray(y_train, dtype=float)
    cols = list(keys_train.columns)
    table = df.groupby(cols)["_y"].mean()
    overall = float(df["_y"].mean())
    return lambda keys: np.array([table.get(tuple(r), overall) for r in keys[cols].itertuples(index=False)])


# ---- classification benchmarks
def base_rate_probability(y_train) -> float:
    return float(np.mean(y_train))


def label_distribution(y_train) -> dict:
    vals, counts = np.unique(y_train, return_counts=True)
    return dict(zip(vals.tolist(), (counts / counts.sum()).tolist()))


def expected_accuracy_of_sampling_labels(y_true, dist: dict) -> float:
    """Accuracy of guessing each label at random from the training label distribution."""
    y_true = np.asarray(y_true)
    return float(sum(dist.get(v, 0.0) * np.mean(y_true == v) for v in np.unique(y_true)))


# ---- forecasting benchmarks
def persistence_forecast(history, horizon: int = 1) -> np.ndarray:
    """Tomorrow equals today: for each t, the value `horizon` steps earlier."""
    history = np.asarray(history, dtype=float)
    return history[:-horizon]


def same_period_last_year(history, season: int = 12) -> np.ndarray:
    history = np.asarray(history, dtype=float)
    return history[:-season]


# ---- maintenance and anomalies and recommendation
def fixed_interval_maintenance(days_since_service, interval: int):
    """Service when more than `interval` days have passed."""
    return np.asarray(days_since_service) >= interval


def percentile_anomaly_threshold(train_values, q: float = 0.99) -> float:
    return float(np.quantile(train_values, q))


def most_popular_in_last_category(history: list[list[str]], category_of: dict[str, str], k: int = 1):
    """For a user whose last item was in category C, recommend the k most popular items of C in the training history."""
    from collections import Counter

    pop = Counter(i for session in history for i in session)

    def recommend(last_item: str) -> list[str]:
        cat = category_of[last_item]
        ranked = sorted((i for i in pop if category_of.get(i) == cat), key=lambda i: (-pop[i], i))
        return ranked[:k]

    return recommend


# ---- evaluation helpers
def mae(y, p) -> float:
    return float(np.mean(np.abs(np.asarray(y) - np.asarray(p))))


def per_stratum_mae(df: pd.DataFrame, strata: str, y: str, pred_model, pred_bench) -> pd.DataFrame:
    """MAE of the model and of the benchmark in every stratum, and the ratio of model error to benchmark error."""
    rows = []
    for s, g in df.groupby(strata):
        m, b = mae(g[y], pred_model[g.index]), mae(g[y], pred_bench[g.index])
        rows.append({"stratum": s, "n": len(g), "model": m, "benchmark": b, "ratio": m / b})
    return pd.DataFrame(rows)


def simulate_panel(y_true, error_rates, seed: int = 0) -> np.ndarray:
    """One 0/1 prediction vector per rater; a rater with error rate e flips each true label with probability e."""
    rng = np.random.default_rng(seed)
    y_true = np.asarray(y_true)
    return np.array([np.where(rng.random(len(y_true)) < e, 1 - y_true, y_true) for e in error_rates])


def panel_percentile(model_pred, panel_preds) -> dict:
    """Use the majority vote of the panel as the reference, score each rater (and the model) against it, and report
    the share of raters the model beats (by accuracy against the majority)."""
    panel_preds = np.asarray(panel_preds)
    majority = (panel_preds.mean(axis=0) > 0.5).astype(int)
    rater_acc = (panel_preds == majority).mean(axis=1)
    model_acc = float((np.asarray(model_pred) == majority).mean())
    return {"model": model_acc, "raters": rater_acc, "percentile": float((rater_acc < model_acc).mean() * 100)}
