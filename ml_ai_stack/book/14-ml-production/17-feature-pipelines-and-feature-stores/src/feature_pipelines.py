"""Feature pipelines from scratch: a transaction log, a daily batch feature job and its
backfill, point-in-time joins, an online store with freshness, and a training-serving
skew check. Times are in days (float); day d runs from d to d + 1."""
from __future__ import annotations

import bisect
import hashlib
from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

FEATURES = ["txn_count_1d", "txn_count_7d", "amount_mean_30d", "chargebacks_90d"]


# ---------------------------------------------------------------- the event log
def make_events(n_users: int = 600, n_days: int = 180, label_delay: float = 20.0,
                seed: int = 0) -> pd.DataFrame:
    """Card transactions. Accounts are sometimes taken over for up to two days; a takeover
    adds a burst of large fraudulent transactions. A fifth of users are risky (taken over
    more often). The fraud label (a chargeback) only becomes known `label_delay` days
    after the transaction, in column `label_ts`."""
    rng = np.random.default_rng(seed)
    risky = rng.random(n_users) < 0.2
    rate = rng.gamma(2.0, 0.4, n_users)                 # normal transactions per day
    spend = rng.lognormal(3.5, 0.5, n_users)             # typical amount per user
    rows = []
    for u in range(n_users):
        n = rng.poisson(rate[u] * n_days)
        ts = rng.uniform(0, n_days, n)
        amt = spend[u] * rng.lognormal(0, 0.4, n)
        rows.append(pd.DataFrame({"user_id": u, "ts": ts, "amount": amt, "is_fraud": 0}))
        p_takeover = 0.01 if risky[u] else 0.002
        for start in np.flatnonzero(rng.random(n_days) < p_takeover):
            k = 3 + rng.poisson(5)
            fts = start + rng.uniform(0, 2.0, k)
            famt = spend[u] * rng.lognormal(0.8, 0.5, k)
            rows.append(pd.DataFrame({"user_id": u, "ts": fts, "amount": famt, "is_fraud": 1}))
    ev = pd.concat(rows, ignore_index=True)
    ev = ev[ev.ts < n_days].sort_values(["ts", "user_id"]).reset_index(drop=True)
    ev["label_ts"] = ev.ts + label_delay
    ev["amount"] = ev.amount.round(2)
    return ev


# ---------------------------------------------------------------- the batch feature job
def daily_features(events: pd.DataFrame, day: int, landing_delay: float = 0.25,
                   respect_label_delay: bool = True) -> pd.DataFrame:
    """The batch job for `day`: per-user features over the events up to the end of the day.
    `feature_ts` is the time the values describe (end of day); `created_ts` is when the
    row lands in the offline store (the job runs after midnight and takes a while)."""
    end = day + 1.0
    past = events[events.ts < end]
    users = np.sort(past.user_id.unique())
    g = past.groupby("user_id")
    out = pd.DataFrame({"user_id": users})
    out["feature_ts"] = end
    out["created_ts"] = end + landing_delay
    out["txn_count_1d"] = out.user_id.map(past[past.ts >= end - 1].groupby("user_id").size()).fillna(0)
    out["txn_count_7d"] = out.user_id.map(past[past.ts >= end - 7].groupby("user_id").size()).fillna(0)
    m30 = past[past.ts >= end - 30].groupby("user_id").amount.mean()
    out["amount_mean_30d"] = out.user_id.map(m30).fillna(out.user_id.map(g.amount.mean()))
    known = past[(past.ts >= end - 90) & (past.is_fraud == 1)]
    if respect_label_delay:
        known = known[known.label_ts <= end]
    out["chargebacks_90d"] = out.user_id.map(known.groupby("user_id").size()).fillna(0)
    out[["txn_count_1d", "txn_count_7d", "chargebacks_90d"]] = \
        out[["txn_count_1d", "txn_count_7d", "chargebacks_90d"]].astype(int)
    out["amount_mean_30d"] = out.amount_mean_30d.round(4)
    return out


def backfill(events: pd.DataFrame, first_day: int, last_day: int, landing_delay=0.25,
             respect_label_delay: bool = True) -> pd.DataFrame:
    """Run the daily job for every day in [first_day, last_day], as if it had run each night.
    `landing_delay` is a number or a function of the day (to simulate late runs)."""
    parts = []
    for d in range(first_day, last_day + 1):
        delay = landing_delay(d) if callable(landing_delay) else landing_delay
        parts.append(daily_features(events, d, delay, respect_label_delay))
    return pd.concat(parts, ignore_index=True)


def table_digest(table: pd.DataFrame) -> str:
    """Content hash of a feature table, independent of row order: proves a rerun is identical."""
    t = table.sort_values(["user_id", "feature_ts"]).reset_index(drop=True)
    return hashlib.sha256(pd.util.hash_pandas_object(t, index=False).values.tobytes()).hexdigest()[:12]


# ---------------------------------------------------------------- joins for training
def point_in_time_join(requests: pd.DataFrame, table: pd.DataFrame,
                       time_col: str = "created_ts") -> pd.DataFrame:
    """For each request (user_id, ts) take the newest feature row whose `time_col` is at or
    before ts. With time_col="created_ts" this is what production could actually see.
    Requests with no earlier row get NaN features."""
    by_user: dict[int, tuple[list[float], list[int]]] = {}
    for i, (u, t) in enumerate(zip(table.user_id.to_numpy(), table[time_col].to_numpy())):
        times, idx = by_user.setdefault(int(u), ([], []))
        times.append(float(t))
        idx.append(i)
    for times, idx in by_user.values():
        order = np.argsort(times, kind="stable")
        times[:] = [times[k] for k in order]
        idx[:] = [idx[k] for k in order]
    picked = []
    for u, t in zip(requests.user_id.to_numpy(), requests.ts.to_numpy()):
        times, idx = by_user.get(int(u), ([], []))
        k = bisect.bisect_right(times, float(t)) - 1
        picked.append(idx[k] if k >= 0 else -1)
    cols = ["feature_ts"] + FEATURES
    vals = table[cols].to_numpy(dtype=float)
    picked = np.array(picked)
    feats = np.where(picked[:, None] >= 0, vals[np.maximum(picked, 0)], np.nan)
    out = requests.reset_index(drop=True).copy()
    out[cols] = feats
    return out


def same_day_join(requests: pd.DataFrame, table: pd.DataFrame) -> pd.DataFrame:
    """The tempting shortcut: join each request to the snapshot of its own calendar day.
    That snapshot was computed at the end of the day, so it contains the rest of the day."""
    key = requests.assign(feature_ts=np.floor(requests.ts) + 1.0)
    out = key.reset_index(drop=True).merge(table[["user_id", "feature_ts"] + FEATURES],
                                           on=["user_id", "feature_ts"], how="left")
    return out


# ---------------------------------------------------------------- request-time features
def count_last_24h(events: pd.DataFrame, requests: pd.DataFrame) -> np.ndarray:
    """Transactions by the same user in the 24 hours before each request (excluding it):
    the kind of feature only a streaming or on-request computation can keep fresh."""
    by_user = {u: np.sort(g.ts.to_numpy()) for u, g in events.groupby("user_id")}
    out = np.empty(len(requests))
    for i, (u, t) in enumerate(zip(requests.user_id.to_numpy(), requests.ts.to_numpy())):
        ts = by_user.get(u, np.array([]))
        out[i] = np.searchsorted(ts, t, "left") - np.searchsorted(ts, t - 1.0, "left")
    return out


def model_matrix(df: pd.DataFrame, realtime: bool = False) -> np.ndarray:
    """Turn joined features into model inputs. Missing history becomes zeros."""
    f = df[FEATURES].fillna(0.0)
    mean = df.amount_mean_30d.fillna(df.amount)
    cols = [np.log1p(f.txn_count_1d), np.log1p(f.txn_count_7d), np.log1p(f.chargebacks_90d),
            np.log(df.amount / mean)]
    if realtime:
        cols.append(np.log1p(df.count_24h))
    return np.column_stack(cols)


def fit_and_score(train: pd.DataFrame, test: pd.DataFrame, realtime: bool = False) -> tuple[float, float]:
    """Fit a logistic regression on `train`; return (AUC on train, AUC on test)."""
    clf = LogisticRegression(max_iter=1000)
    xtr, xte = model_matrix(train, realtime), model_matrix(test, realtime)
    clf.fit(xtr, train.is_fraud)
    return (roc_auc_score(train.is_fraud, clf.predict_proba(xtr)[:, 1]),
            roc_auc_score(test.is_fraud, clf.predict_proba(xte)[:, 1]))


# ---------------------------------------------------------------- the online store
@dataclass
class OnlineStore:
    """Latest feature row per user, as of the last materialization."""
    rows: dict
    as_of: float

    def get(self, user_id: int) -> dict | None:
        return self.rows.get(int(user_id))


def materialize(table: pd.DataFrame, as_of: float) -> OnlineStore:
    """Copy the newest row per user that had landed by `as_of` into a key-value store."""
    landed = table[table.created_ts <= as_of].sort_values("feature_ts")
    latest = landed.groupby("user_id").tail(1)
    rows = {int(r.user_id): {c: getattr(r, c) for c in ["feature_ts"] + FEATURES}
            for r in latest.itertuples(index=False)}
    return OnlineStore(rows, as_of)


def feature_age(joined: pd.DataFrame) -> pd.Series:
    """How old the served values were, in hours: request time minus the time they describe."""
    return (joined.ts - joined.feature_ts) * 24.0


def freshness_report(ages_h: pd.Series, sla_h: float) -> dict:
    """Median and p99 age, and the share of requests served older than the SLA."""
    a = ages_h.dropna()
    return {"p50_h": round(float(a.median()), 1), "p99_h": round(float(a.quantile(0.99)), 1),
            "over_sla": round(float((a > sla_h).mean()), 4)}


# ---------------------------------------------------------------- training-serving skew
def serving_amount_mean(events: pd.DataFrame, requests: pd.DataFrame, last_n: int = 30) -> np.ndarray:
    """A re-implementation written for the serving path: the mean of the user's last
    `last_n` transactions before the request, instead of the last 30 *days* that the
    batch job (and so training) uses. It looks equivalent and is not."""
    by_user = {u: (g.ts.to_numpy(), g.amount.to_numpy())
               for u, g in events.sort_values("ts").groupby("user_id")}
    out = np.full(len(requests), np.nan)
    for i, (u, t) in enumerate(zip(requests.user_id.to_numpy(), requests.ts.to_numpy())):
        ts, amt = by_user[u]
        k = np.searchsorted(ts, t, "left")
        if k > 0:
            out[i] = amt[max(0, k - last_n):k].mean()
    return out


def skew_report(served: pd.DataFrame, offline: pd.DataFrame, rtol: float = 1e-3) -> pd.DataFrame:
    """Compare logged serving values with the offline values for the same requests.
    Returns, per feature, the share of requests where they differ beyond `rtol`."""
    rows = []
    for c in FEATURES:
        a, b = served[c].to_numpy(float), offline[c].to_numpy(float)
        both = ~(np.isnan(a) | np.isnan(b))
        diff = np.abs(a[both] - b[both]) > rtol * np.maximum(1.0, np.abs(b[both]))
        rows.append({"feature": c, "mismatch": round(float(diff.mean()), 3),
                     "mean_abs_diff": round(float(np.abs(a[both] - b[both]).mean()), 2)})
    return pd.DataFrame(rows)


# ---------------------------------------------------------------- validation in the pipeline
def validate_batch(batch: pd.DataFrame, previous: pd.DataFrame | None = None,
                   max_drop: float = 0.3) -> list[str]:
    """Checks a new partition must pass before it is published. Returns the failures."""
    problems = []
    if batch[FEATURES].isna().any().any():
        problems.append("null feature values")
    if (batch[["txn_count_1d", "txn_count_7d", "chargebacks_90d"]] < 0).any().any():
        problems.append("negative counts")
    if (batch.txn_count_1d > batch.txn_count_7d).any():
        problems.append("1-day count above 7-day count")
    if previous is not None:
        if len(batch) < (1 - max_drop) * len(previous):
            problems.append(f"row count fell from {len(previous)} to {len(batch)}")
        now, before = int(batch.txn_count_1d.sum()), int(previous.txn_count_1d.sum())
        if now < (1 - max_drop) * before:
            problems.append(f"daily volume fell from {before} to {now}")
    return problems
