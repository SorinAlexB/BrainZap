"""Thousands of per-tenant models from one pipeline template (chapter 15.14, step 8).

One template (validate schema -> features -> train -> evaluate -> gate -> publish top-k) is run for every tenant on
that tenant's private data. A schema contract is checked first; tenants have on / freeze / off controls; the
decision layer can recommend nothing; a discounted Thompson sampler allocates traffic among model versions.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd

SCHEMA = {"customer": "int64", "item": "int64", "clicked": "int64"}


def contract_errors(df: pd.DataFrame, schema: dict[str, str] = SCHEMA) -> list[str]:
    """Column names and dtypes must match the contract exactly (extra columns are allowed, missing or retyped are not)."""
    errs = []
    for col, dt in schema.items():
        if col not in df.columns:
            errs.append(f"missing column {col!r}")
        elif str(df[col].dtype) != dt:
            errs.append(f"column {col!r} is {df[col].dtype}, expected {dt}")
    return errs


def make_tenant_data(seed: int, n_items: int = 30, n_rows: int = 1500, shift: float = 0.0, schema_ok: bool = True,
                     batch: int = 0):
    """A tenant's click log. The tenant `seed` fixes each item's hidden click rate; `batch` draws a fresh sample from
    the same world; `shift` rotates which items are popular (a world change)."""
    base = np.random.default_rng(seed).beta(1.5, 12, n_items)
    rate = np.roll(base, int(shift * n_items))
    r = np.random.default_rng([seed, batch])
    item = r.integers(0, n_items, n_rows)
    df = pd.DataFrame({"customer": r.integers(0, 500, n_rows), "item": item, "clicked": (r.random(n_rows) < rate[item]).astype(int)})
    if not schema_ok:
        df["clicked"] = df["clicked"].astype(float)
    return df, rate


def train_topk(df: pd.DataFrame, n_items: int, k: int = 5, prior: float = 2.0) -> np.ndarray:
    """The tenant model: the k items with the highest smoothed click rate."""
    g = df.groupby("item")["clicked"].agg(["sum", "count"]).reindex(range(n_items), fill_value=0)
    overall = df["clicked"].mean()
    rate = (g["sum"] + prior * overall) / (g["count"] + prior)
    return np.argsort(-rate.to_numpy(), kind="stable")[:k]


def holdout_score(topk: np.ndarray, holdout: pd.DataFrame) -> float:
    """Click rate of the holdout rows that show one of the top-k items."""
    rows = holdout[holdout["item"].isin(topk)]
    return float(rows["clicked"].mean()) if len(rows) else 0.0


class Fleet:
    """tenant -> {state, version, topk, score}. States: on (follow retraining), freeze (keep model), off (recommend nothing)."""

    def __init__(self, tenant_ids):
        self.t = {tid: {"state": "on", "version": 0, "topk": None, "score": None, "last": "new"} for tid in tenant_ids}

    def set_state(self, tid, state: str) -> None:
        if state not in ("on", "freeze", "off"):
            raise ValueError(state)
        self.t[tid]["state"] = state

    def run_round(self, data: dict, n_items: int = 30) -> dict[str, int]:
        """data: tid -> labelled click log. Returns counts of outcomes: promoted, kept, schema_error, frozen, off."""
        counts = {"promoted": 0, "kept": 0, "schema_error": 0, "frozen": 0, "off": 0}
        for tid, rec in self.t.items():
            if rec["state"] == "off":
                rec["last"] = "off"; counts["off"] += 1; continue
            if rec["state"] == "freeze":
                rec["last"] = "frozen"; counts["frozen"] += 1; continue
            df = data[tid]
            if contract_errors(df):
                rec["last"] = "schema_error"; counts["schema_error"] += 1; continue
            half = len(df) // 2
            train, hold = df.iloc[:half], df.iloc[half:]
            cand = train_topk(train, n_items)
            cand_score = holdout_score(cand, hold)
            if rec["topk"] is None or cand_score > holdout_score(rec["topk"], hold):
                rec.update(version=rec["version"] + 1, topk=cand, score=cand_score, last="promoted"); counts["promoted"] += 1
            else:
                rec["last"] = "kept"; counts["kept"] += 1
        return counts

    def health(self) -> dict[str, float]:
        n = len(self.t)
        return {"share_frozen": sum(r["state"] == "freeze" for r in self.t.values()) / n,
                "share_off": sum(r["state"] == "off" for r in self.t.values()) / n}

    def recommend(self, tid):
        rec = self.t[tid]
        return [] if rec["state"] == "off" or rec["topk"] is None else [int(i) for i in rec["topk"]]


def choose_action(p_click: np.ndarray, margin: np.ndarray, k: int, show_cost: float, objective: str = "margin") -> list[int]:
    """Rank by click probability or by expected margin p*margin; recommend NOTHING when the best expected margin is
    below the cost of showing a slot. (The 'nothing' action is part of the decision, not an absent output.)"""
    score = p_click * margin if objective == "margin" else p_click
    order = np.argsort(-score, kind="stable")[:k]
    return [int(i) for i in order if p_click[i] * margin[i] > show_cost]


def assign_push(customers: np.ndarray, seed: int = 0) -> np.ndarray:
    """Push: randomise the whole list up front: exactly half in arm 1."""
    r = np.random.default_rng(seed)
    arm = np.zeros(len(customers), dtype=int)
    arm[r.permutation(len(customers))[: len(customers) // 2]] = 1
    return arm


def assign_pull(customer_id: int, salt: str = "exp1") -> int:
    """Pull: decide on arrival, sticky per customer (a hash of the id), so arm sizes are random, not equal."""
    return int(hashlib.sha256(f"{salt}:{customer_id}".encode()).hexdigest(), 16) % 2


class DiscountedThompson:
    """Beta-Bernoulli Thompson sampling whose counts decay by `gamma` each step, so old evidence fades.
    gamma = 1 is plain Thompson sampling."""

    def __init__(self, n_arms: int, gamma: float = 1.0, seed: int = 0):
        self.a, self.b = np.ones(n_arms), np.ones(n_arms)
        self.gamma, self.rng = gamma, np.random.default_rng(seed)

    def choose(self) -> int:
        return int(np.argmax(self.rng.beta(self.a, self.b)))

    def update(self, arm: int, reward: int) -> None:
        self.a = 1 + self.gamma * (self.a - 1); self.b = 1 + self.gamma * (self.b - 1)
        self.a[arm] += reward; self.b[arm] += 1 - reward


def run_switching(gamma: float, steps: int = 3000, switch_at: int = 1000, seed: int = 0) -> dict[str, float]:
    """Two model versions; their conversion rates swap at `switch_at`. Share of pulls on the better arm after the switch."""
    r = np.random.default_rng(seed + 1)
    bandit = DiscountedThompson(2, gamma, seed)
    good_after = 0
    for t in range(steps):
        p = (0.10, 0.05) if t < switch_at else (0.05, 0.10)
        arm = bandit.choose()
        bandit.update(arm, int(r.random() < p[arm]))
        if t >= switch_at and arm == 1:
            good_after += 1
    return {"share_best_after_switch": good_after / (steps - switch_at)}
