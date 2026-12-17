"""Solutions to the exercises of chapter 14.17 Feature pipelines and feature stores."""
from __future__ import annotations

import sys
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from feature_pipelines import FEATURES, fit_and_score, point_in_time_join  # noqa: E402


def batch_age_bounds(period_h: float, landing_h: float) -> tuple[float, float]:
    """Exercise 1: youngest and oldest age (hours) of a value served from a batch job that
    covers data up to each run boundary, runs every `period_h` and lands `landing_h` later.
    Just after landing the value is `landing_h` old; just before the next lands it is
    `period_h + landing_h` old."""
    return landing_h, period_h + landing_h


def join_with_ttl(requests: pd.DataFrame, table: pd.DataFrame, ttl_days: float) -> pd.DataFrame:
    """Exercise 2: point-in-time join that treats values older than the TTL as missing."""
    out = point_in_time_join(requests, table)
    too_old = (out.ts - out.feature_ts) > ttl_days
    out.loc[too_old, FEATURES] = np.nan
    return out


def known_fraud_rate(events: pd.DataFrame, as_of: float, window_days: float) -> tuple[float, float]:
    """Exercise 3: fraud rate of the last `window_days` before `as_of`, counting only labels
    known by `as_of`, next to the true rate. Recent windows look cleaner than they are."""
    recent = events[(events.ts >= as_of - window_days) & (events.ts < as_of)]
    known = ((recent.is_fraud == 1) & (recent.label_ts <= as_of)).mean()
    return float(known), float(recent.is_fraud.mean())


class StreamingCounter:
    """Exercise 4: per-user count of events in the last `window` days, updated one event at
    a time. Events may arrive out of order by up to `lateness` days; later ones are dropped."""

    def __init__(self, window: float = 1.0, lateness: float = 0.0):
        self.window, self.lateness = window, lateness
        self.seen: dict[int, list[float]] = {}
        self.watermark = -np.inf
        self.dropped = 0

    def add(self, user_id: int, ts: float) -> None:
        if ts < self.watermark - self.lateness:
            self.dropped += 1
            return
        self.watermark = max(self.watermark, ts)
        times = self.seen.setdefault(int(user_id), [])
        times.insert(int(np.searchsorted(times, ts, "right")), ts)
        while times and times[0] < self.watermark - self.window - self.lateness:
            times.pop(0)

    def count(self, user_id: int, t: float) -> int:
        """Events by the user in [t - window, t)."""
        times = self.seen.get(int(user_id), [])
        return int(np.searchsorted(times, t, "left") - np.searchsorted(times, t - self.window, "left"))


def stream_counts(events: pd.DataFrame, window: float = 1.0) -> np.ndarray:
    """Exercise 4: feed events in time order and read the count just before each one."""
    c = StreamingCounter(window)
    out = np.empty(len(events))
    for i, (u, t) in enumerate(zip(events.user_id.to_numpy(), events.ts.to_numpy())):
        out[i] = c.count(u, t)
        c.add(u, t)
    return out


def log_and_wait(train_logged: pd.DataFrame, test_logged: pd.DataFrame) -> tuple[float, float]:
    """Exercise 5: train on the features the service actually logged (skew included) and test
    on logged features. Consistency restores accuracy even though the definition is odd."""
    return fit_and_score(train_logged, test_logged)
