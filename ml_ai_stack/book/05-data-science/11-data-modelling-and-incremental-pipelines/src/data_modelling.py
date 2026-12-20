"""Data modelling and incremental pipelines: idempotent loads with MERGE, slowly changing dimensions
(type 2) and as-of joins, incremental loads with watermarks and late-arriving data, partition-overwrite
backfills, data contracts with schema-evolution rules, and table snapshots with time travel (the idea
behind Delta Lake and Apache Iceberg). Chapter 5.11."""
from __future__ import annotations

import copy
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

PLANS = ["free", "basic", "pro"]
PRICE = {"free": 0.0, "basic": 10.0, "pro": 30.0}


# ---------------------------------------------------------------- a small operational system
def simulate_source(days: int = 30, n_customers: int = 200, seed: int = 0):
    """Daily snapshots of an operational `customers` table (id, plan, country), where customers upgrade,
    downgrade, move and sign up over time, and an `orders` event log where each order carries its event
    time and the (later) time it reached the warehouse; about 10% arrive one to three days late."""
    rng = np.random.default_rng(seed)
    cust = pd.DataFrame({"customer_id": np.arange(n_customers),
                         "plan": rng.choice(PLANS, n_customers, p=[0.5, 0.35, 0.15]),
                         "country": rng.choice(["DE", "FR", "RO", "US"], n_customers)})
    snapshots, orders = {}, []
    next_id = n_customers
    for day in range(days):
        if day > 0:
            change = rng.random(len(cust)) < 0.03
            cust.loc[change, "plan"] = rng.choice(PLANS, change.sum(), p=[0.2, 0.4, 0.4])
            move = rng.random(len(cust)) < 0.005
            cust.loc[move, "country"] = rng.choice(["DE", "FR", "RO", "US"], move.sum())
            new = rng.integers(0, 4)
            cust = pd.concat([cust, pd.DataFrame({"customer_id": np.arange(next_id, next_id + new),
                                                  "plan": rng.choice(PLANS, new), "country": rng.choice(["DE", "US"], new)})],
                             ignore_index=True)
            next_id += new
        snapshots[day] = cust.copy()
        paying = cust[cust.plan != "free"]
        n_orders = rng.poisson(0.2 * len(paying))
        buyers = paying.sample(n_orders, replace=True, random_state=int(rng.integers(1 << 30)))
        delay = np.where(rng.random(n_orders) < 0.1, rng.integers(1, 4, n_orders), 0)
        orders.append(pd.DataFrame({"order_id": [f"o{day}-{i}" for i in range(n_orders)],
                                    "customer_id": buyers.customer_id.to_numpy(),
                                    "amount": buyers.plan.map(PRICE).to_numpy() * rng.uniform(0.8, 1.2, n_orders).round(2),
                                    "event_day": day, "arrival_day": day + delay}))
    return snapshots, pd.concat(orders, ignore_index=True)


# ---------------------------------------------------------------- idempotent loads
def naive_append(target: pd.DataFrame, batch: pd.DataFrame) -> pd.DataFrame:
    return pd.concat([target, batch], ignore_index=True)


def merge_upsert(target: pd.DataFrame, batch: pd.DataFrame, key: str) -> pd.DataFrame:
    """MERGE: rows whose key exists are updated, new keys inserted. Running it twice with the same batch
    gives the same table (idempotent)."""
    if target.empty:
        return batch.drop_duplicates(key, keep="last").reset_index(drop=True)
    rest = target[~target[key].isin(batch[key])]
    return pd.concat([rest, batch.drop_duplicates(key, keep="last")], ignore_index=True).sort_values(key).reset_index(drop=True)


# ---------------------------------------------------------------- slowly changing dimension, type 2
def scd2_apply(dim: pd.DataFrame | None, snapshot: pd.DataFrame, day: int, key: str, tracked: list[str]) -> pd.DataFrame:
    """Apply one day's snapshot to a type-2 dimension: a changed row is closed (valid_to = day,
    is_current = False) and a new version opened (valid_from = day); new keys get their first version; keys
    missing from the snapshot are closed. valid_to of an open row is a large sentinel."""
    OPEN = 10 ** 9
    snap = snapshot[[key] + tracked].copy()
    if dim is None or dim.empty:
        snap["valid_from"], snap["valid_to"], snap["is_current"] = day, OPEN, True
        return snap.reset_index(drop=True)
    dim = dim.copy()
    cur = dim[dim.is_current]
    merged = cur.merge(snap, on=key, how="outer", suffixes=("_old", ""), indicator=True)
    changed = merged[(merged._merge == "both") & np.any([merged[c + "_old"] != merged[c] for c in tracked], axis=0)][key]
    gone = merged[merged._merge == "left_only"][key]
    new = merged[merged._merge == "right_only"][key]
    close = dim.is_current & dim[key].isin(pd.concat([changed, gone]))
    dim.loc[close, "valid_to"] = day
    dim.loc[close, "is_current"] = False
    opened = snap[snap[key].isin(pd.concat([changed, new]))].copy()
    opened["valid_from"], opened["valid_to"], opened["is_current"] = day, OPEN, True
    return pd.concat([dim, opened], ignore_index=True)


def as_of_join(facts: pd.DataFrame, dim: pd.DataFrame, key: str, time_col: str) -> pd.DataFrame:
    """Attach to each fact the dimension version that was valid at the fact's time:
    valid_from <= time < valid_to."""
    m = facts.merge(dim, on=key, how="left")
    ok = (m.valid_from <= m[time_col]) & (m[time_col] < m.valid_to)
    return m[ok].drop(columns=["valid_from", "valid_to", "is_current"]).reset_index(drop=True)


# ---------------------------------------------------------------- incremental loads
def incremental_load(orders: pd.DataFrame, run_days, watermark_col: str, lookback: int = 0) -> pd.DataFrame:
    """Run a daily incremental job. On run day d the warehouse can see orders with arrival_day <= d. The
    job loads rows whose `watermark_col` is greater than the high-water mark from the previous run minus
    `lookback` days, MERGEs them by order_id, and advances the mark to d. Returns the loaded table."""
    table = pd.DataFrame(columns=orders.columns)
    mark = -1
    for d in run_days:
        visible = orders[orders.arrival_day <= d]
        batch = visible[visible[watermark_col] > mark - lookback]
        table = merge_upsert(table, batch, "order_id")
        mark = d
    return table


def daily_revenue(orders: pd.DataFrame) -> pd.Series:
    return orders.groupby("event_day").amount.sum().round(2)


# ---------------------------------------------------------------- partitions and backfills
def build_partition(orders: pd.DataFrame, day: int, fx: float = 1.0) -> pd.DataFrame:
    """One daily partition of a revenue summary table (by customer), with amounts converted by `fx`."""
    part = orders[orders.event_day == day].groupby("customer_id", as_index=False).amount.sum()
    part["amount"] = (part.amount * fx).round(2)
    part["day"] = day
    return part


def write_partitions(table: dict, orders: pd.DataFrame, days, fx: float = 1.0, mode: str = "overwrite") -> dict:
    """Write daily partitions into a {day: DataFrame} table. 'overwrite' replaces each partition (safe to
    rerun); 'append' adds rows to it (duplicates on rerun)."""
    table = dict(table)
    for d in days:
        part = build_partition(orders, d, fx)
        table[d] = part if mode == "overwrite" or d not in table else pd.concat([table[d], part], ignore_index=True)
    return table


def table_total(table: dict) -> float:
    return round(sum(p.amount.sum() for p in table.values()), 2)


# ---------------------------------------------------------------- data contracts
@dataclass
class Contract:
    """Columns with a type, whether nulls are allowed, and optional allowed values; plus a uniqueness key."""
    columns: dict
    key: str | None = None

    def validate(self, df: pd.DataFrame) -> list[str]:
        problems = []
        for col, spec in self.columns.items():
            if col not in df.columns:
                problems.append(f"missing column {col}")
                continue
            kind = df[col].dtype.kind
            if spec["type"] == "int" and kind not in "iu":
                problems.append(f"{col}: expected int, got {df[col].dtype}")
            if spec["type"] == "float" and kind not in "fiu":
                problems.append(f"{col}: expected float, got {df[col].dtype}")
            if spec["type"] == "str" and kind not in "OUT":
                problems.append(f"{col}: expected str, got {df[col].dtype}")
            if not spec.get("nullable", False) and df[col].isna().any():
                problems.append(f"{col}: {int(df[col].isna().sum())} nulls")
            if "allowed" in spec:
                bad = ~df[col].dropna().isin(spec["allowed"])
                if bad.any():
                    problems.append(f"{col}: {int(bad.sum())} values outside {spec['allowed']}")
        if self.key and df[self.key].duplicated().any():
            problems.append(f"{self.key}: {int(df[self.key].duplicated().sum())} duplicate keys")
        return problems


def compatible_change(old: Contract, new: Contract) -> list[str]:
    """Backward-compatibility rules for consumers that read with the old contract: a column may be added if
    it is nullable; a column may not be removed, renamed, change type, become nullable, or gain allowed
    values its consumers do not expect."""
    issues = []
    for col, spec in old.columns.items():
        if col not in new.columns:
            issues.append(f"removed column {col}")
            continue
        n = new.columns[col]
        if n["type"] != spec["type"]:
            issues.append(f"{col}: type {spec['type']} -> {n['type']}")
        if n.get("nullable", False) and not spec.get("nullable", False):
            issues.append(f"{col}: became nullable")
        if "allowed" in spec and set(n.get("allowed", [])) - set(spec["allowed"]):
            issues.append(f"{col}: new values {sorted(set(n['allowed']) - set(spec['allowed']))}")
    for col, n in new.columns.items():
        if col not in old.columns and not n.get("nullable", False):
            issues.append(f"added required column {col}")
    return issues


# ---------------------------------------------------------------- snapshots and time travel
@dataclass
class SnapshotTable:
    """A table stored as immutable data files plus a log of versions; each version lists the files that
    make up the table. Writers create new files and commit a new version atomically (compare-and-swap on the
    version number); readers pick any version. This is the core of Delta Lake and Iceberg."""
    files: dict = field(default_factory=dict)
    versions: list = field(default_factory=lambda: [[]])
    _next: int = 0

    def _new_file(self, df: pd.DataFrame) -> str:
        name = f"part-{self._next:04d}"
        self._next += 1
        self.files[name] = df.copy()
        return name

    def commit(self, add=(), remove=(), expected_version: int | None = None) -> int:
        if expected_version is not None and expected_version != len(self.versions) - 1:
            raise RuntimeError(f"conflict: table is at version {len(self.versions) - 1}, expected {expected_version}")
        new = [f for f in self.versions[-1] if f not in set(remove)] + [self._new_file(d) for d in add]
        self.versions.append(new)
        return len(self.versions) - 1

    def read(self, version: int | None = None) -> pd.DataFrame:
        v = self.versions[-1 if version is None else version]
        return pd.concat([self.files[f] for f in v], ignore_index=True) if v else pd.DataFrame()

    def delete_where(self, pred, expected_version: int | None = None) -> int:
        """Copy-on-write delete: rewrite every file that has matching rows without them."""
        cur = self.versions[-1]
        touched, rewritten = [], []
        for f in cur:
            df = self.files[f]
            mask = pred(df)
            if mask.any():
                touched.append(f)
                rewritten.append(df[~mask])
        return self.commit(add=rewritten, remove=touched, expected_version=expected_version)
