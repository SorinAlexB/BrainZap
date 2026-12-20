"""Feature pipelines for ML: window features from event logs, point-in-time correct training sets (an
as-of join written from scratch and checked against pandas), the leakage that a 'latest value' join
causes, batch versus streaming computation of the same feature and the skew a small difference creates,
an online feature store with TTL and materialisation, and skew detection from logged serving features.
Chapter 5.12."""
from __future__ import annotations

import bisect
from collections import defaultdict, deque

import numpy as np
import pandas as pd


def simulate_events(n_users: int = 400, days: int = 120, seed: int = 0) -> pd.DataFrame:
    """Purchase events (user_id, ts in fractional days, amount). Each user has an activity rate that drifts;
    some users churn (stop buying) at a random day, after a period of declining activity."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        rate = rng.gamma(2.0, 0.4)
        churn_day = rng.uniform(30, days + 60)
        t = rng.exponential(1 / rate)
        while t < min(days, churn_day):
            decline = 1.0 if churn_day - t > 20 else (churn_day - t) / 20
            if rng.random() < max(decline, 0.1):
                rows.append((u, t, round(float(rng.gamma(2.0, 15.0)), 2)))
            t += rng.exponential(1 / rate)
    return pd.DataFrame(rows, columns=["user_id", "ts", "amount"]).sort_values("ts").reset_index(drop=True)


def make_labels(events: pd.DataFrame, label_days, horizon: float = 14.0) -> pd.DataFrame:
    """For each user active in the 30 days before a label day, label 1 if they make no purchase in the next
    `horizon` days (churn)."""
    rows = []
    by_user = {u: g.ts.to_numpy() for u, g in events.groupby("user_id")}
    for d in label_days:
        for u, ts in by_user.items():
            i = np.searchsorted(ts, d)
            if i > 0 and ts[i - 1] >= d - 30:
                future = (i < len(ts)) and ts[i] < d + horizon
                rows.append((u, float(d), int(not future)))
    return pd.DataFrame(rows, columns=["user_id", "ts", "churned"])


# ---------------------------------------------------------------- batch feature computation
def window_features(events: pd.DataFrame, at: pd.DataFrame) -> pd.DataFrame:
    """For each (user_id, ts) row of `at`, features from events strictly before ts: purchases in the last 7
    and 30 days, spend in the last 30 days, and days since the last purchase (999 if none)."""
    by_user = {u: (g.ts.to_numpy(), g.amount.to_numpy()) for u, g in events.groupby("user_id")}
    out = []
    for u, t in zip(at.user_id.to_numpy(), at.ts.to_numpy()):
        ts, am = by_user.get(u, (np.array([]), np.array([])))
        hi = np.searchsorted(ts, t, side="left")
        lo7 = np.searchsorted(ts, t - 7, side="left")
        lo30 = np.searchsorted(ts, t - 30, side="left")
        out.append((hi - lo7, hi - lo30, float(am[lo30:hi].sum()), float(t - ts[hi - 1]) if hi else 999.0))
    return pd.DataFrame(out, columns=["n_7d", "n_30d", "spend_30d", "days_since"], index=at.index)


FEATURES = ["n_7d", "n_30d", "spend_30d", "days_since"]


def snapshot_features(events: pd.DataFrame, as_of: float) -> pd.DataFrame:
    """The feature table a nightly job writes: one row per user, computed at time `as_of`."""
    users = pd.DataFrame({"user_id": sorted(events.user_id.unique())})
    users["ts"] = as_of
    return pd.concat([users, window_features(events, users)], axis=1)


# ---------------------------------------------------------------- point-in-time joins
def asof_join(left: pd.DataFrame, right: pd.DataFrame, key: str, time: str, strict: bool = True) -> pd.DataFrame:
    """For each left row, attach the latest right row with the same key and a timestamp before the left
    timestamp (strictly before if `strict`, so a feature computed at the label time itself is excluded).
    Rows with no earlier right row get NaN."""
    idx = defaultdict(list)
    for i, (k, t) in enumerate(zip(right[key].to_numpy(), right[time].to_numpy())):
        idx[k].append((t, i))
    for k in idx:
        idx[k].sort()
    cols = [c for c in right.columns if c not in (key, time)]
    rows = []
    for k, t in zip(left[key].to_numpy(), left[time].to_numpy()):
        lst = idx.get(k, [])
        times = [x[0] for x in lst]
        pos = bisect.bisect_left(times, t) if strict else bisect.bisect_right(times, t)
        rows.append(right.iloc[lst[pos - 1][1]][cols].to_numpy() if pos else [np.nan] * len(cols))
    return pd.concat([left.reset_index(drop=True), pd.DataFrame(rows, columns=cols)], axis=1)


# ---------------------------------------------------------------- streaming computation
class StreamingFeatures:
    """Maintain the same features online, one event at a time, as a streaming job would: per user a deque
    of (ts, amount) within the last 30 days, evicted as time moves on."""

    def __init__(self):
        self.q = defaultdict(deque)
        self.last = {}

    def update(self, user, ts, amount):
        self.q[user].append((ts, amount))
        self.last[user] = ts

    def get(self, user, now) -> dict:
        q = self.q[user]
        while q and q[0][0] < now - 30:
            q.popleft()
        return {"n_7d": sum(1 for t, _ in q if t >= now - 7), "n_30d": len(q),
                "spend_30d": float(sum(a for _, a in q)),
                "days_since": float(now - self.last[user]) if user in self.last else 999.0}


def replay(events: pd.DataFrame, requests: pd.DataFrame, include_current: bool = False, lag: float = 0.0) -> pd.DataFrame:
    """Replay events and prediction requests in time order through a streaming feature job; each request
    reads the features as of its timestamp. With include_current, an event at exactly the request's time is
    applied before the read (the online path sees the purchase that triggered the request; the batch
    definition, strictly before, does not). `lag` delays event processing (the pipeline is behind)."""
    sf = StreamingFeatures()
    ev = events.assign(proc=events.ts + lag).sort_values("proc")
    proc, users, tss, ams = ev.proc.to_numpy(), ev.user_id.to_numpy(), ev.ts.to_numpy(), ev.amount.to_numpy()
    order = np.argsort(requests.ts.to_numpy(), kind="stable")
    out = [None] * len(requests)
    i = 0
    for j in order:
        u, t = requests.user_id.iloc[j], requests.ts.iloc[j]
        while i < len(ev) and (proc[i] < t or (include_current and proc[i] == t)):
            sf.update(users[i], tss[i], ams[i])
            i += 1
        out[j] = sf.get(u, t)
    return pd.DataFrame(out, index=requests.index)


# ---------------------------------------------------------------- online store
class OnlineStore:
    """Latest feature values per key with a write time; reads older than `ttl` return defaults, so a
    broken pipeline produces visible defaults instead of silently stale values."""

    def __init__(self, ttl: float, defaults: dict):
        self.data, self.ttl, self.defaults = {}, ttl, defaults

    def materialise(self, table: pd.DataFrame, key: str, written_at: float):
        for row in table.to_dict("records"):
            self.data[row[key]] = (written_at, {f: row[f] for f in self.defaults})

    def get(self, k, now) -> tuple[dict, bool]:
        if k in self.data and now - self.data[k][0] <= self.ttl:
            return self.data[k][1], True
        return dict(self.defaults), False


def skew_report(served: pd.DataFrame, recomputed: pd.DataFrame, features, tol: float = 1e-6) -> pd.DataFrame:
    """Per feature: share of requests where the served value differs from an offline recomputation, and
    the mean absolute difference."""
    rows = []
    for f in features:
        d = (served[f].astype(float) - recomputed[f].astype(float)).abs()
        rows.append((f, float((d > tol).mean()), float(d.mean())))
    return pd.DataFrame(rows, columns=["feature", "mismatch_rate", "mean_abs_diff"])
