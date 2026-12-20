"""Reference solutions for the chapter 5.12 exercises."""
from __future__ import annotations

import numpy as np
import pandas as pd

from feature_pipelines import FEATURES


def asof_join_tolerance(left, right, key, time, tolerance: float) -> pd.DataFrame:
    """As-of join (strictly before) that ignores feature rows older than `tolerance`."""
    out = pd.merge_asof(left.sort_values(time), right.sort_values(time), on=time, by=key,
                        allow_exact_matches=False, tolerance=tolerance)
    return out.sort_index()


def leakage_check(train: pd.DataFrame, feature_time_col: str, label_time_col: str) -> float:
    """Share of training rows whose features were computed at or after the label time (should be 0)."""
    return float((train[feature_time_col] >= train[label_time_col]).mean())


def ewm_spend(events: pd.DataFrame, at: pd.DataFrame, half_life: float = 7.0) -> pd.Series:
    """Exponentially decayed spend before each (user_id, ts): sum of amount * 0.5^((ts - t_i) / half_life)."""
    by_user = {u: (g.ts.to_numpy(), g.amount.to_numpy()) for u, g in events.groupby("user_id")}
    vals = []
    for u, t in zip(at.user_id.to_numpy(), at.ts.to_numpy()):
        ts, am = by_user.get(u, (np.array([]), np.array([])))
        m = ts < t
        vals.append(float((am[m] * 0.5 ** ((t - ts[m]) / half_life)).sum()))
    return pd.Series(vals, index=at.index, name="ewm_spend")


def psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    """Population stability index between training and serving values of one feature."""
    edges = np.unique(np.quantile(expected, np.linspace(0, 1, bins + 1)))
    e = np.histogram(expected, edges)[0] / len(expected)
    a = np.histogram(np.clip(actual, edges[0], edges[-1]), edges)[0] / len(actual)
    e, a = np.clip(e, 1e-6, None), np.clip(a, 1e-6, None)
    return float(np.sum((a - e) * np.log(a / e)))


def training_from_logs(served_log: pd.DataFrame, labels: pd.DataFrame) -> pd.DataFrame:
    """Build training rows by joining logged served features (request_id, features) to labels that arrive
    later (request_id, label): no recomputation, so no skew."""
    return served_log.merge(labels, on="request_id", how="inner")
