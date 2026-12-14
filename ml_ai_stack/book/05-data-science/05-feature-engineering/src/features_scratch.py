"""Chapter 5.5: feature transformers written from scratch, plus a synthetic rental dataset.

Every transformer follows scikit-learn's contract: `fit` learns statistics from
training data only, `transform` applies them to any data.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.utils import murmurhash3_32


def make_rentals(n: int = 2000, seed: int = 0) -> pd.DataFrame:
    """Synthetic apartment listings with a known data-generating process for the monthly rent.

    log(rent) = 2.6 + 0.9 log(area) + neighborhood effect + 0.08 balcony
                + 0.05 cos(2 pi (month - 7) / 12) + noise.
    `agent_id` has 400 levels and no effect on rent at all.
    """
    rng = np.random.default_rng(seed)
    hoods = [f"N{i:02d}" for i in range(40)]
    hood_effect = dict(zip(hoods, rng.normal(0, 0.25, len(hoods))))
    pop = rng.dirichlet(np.ones(len(hoods)) * 0.8)              # some neighborhoods are rare
    hood = rng.choice(hoods, n, p=pop)
    area = np.round(np.exp(rng.normal(4.1, 0.35, n)), 1)        # m^2, right-skewed
    rooms = np.clip(np.round(area / 25 + rng.normal(0, 0.6, n)), 1, 7).astype(int)
    month = rng.integers(1, 13, n)
    balcony = rng.random(n) < 0.4
    agent = rng.integers(0, 400, n)
    log_rent = (2.6 + 0.9 * np.log(area) + np.vectorize(hood_effect.get)(hood) + 0.08 * balcony
                + 0.05 * np.cos(2 * np.pi * (month - 7) / 12) + rng.normal(0, 0.12, n))
    return pd.DataFrame({
        "area": area, "rooms": rooms, "neighborhood": hood, "month": month,
        "balcony": balcony, "agent_id": [f"A{a:03d}" for a in agent],
        "rent": np.round(np.exp(log_rent), 0),
    })


class StandardScalerScratch:
    """z = (x - mean) / std per column, with mean and std (ddof=0) learned in fit."""

    def fit(self, X: np.ndarray) -> "StandardScalerScratch":
        X = np.asarray(X, dtype=float)
        self.mean_ = X.mean(axis=0)
        self.scale_ = X.std(axis=0)
        self.scale_[self.scale_ == 0] = 1.0                    # constant column: leave it centered
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return (np.asarray(X, dtype=float) - self.mean_) / self.scale_


class OneHotScratch:
    """One 0/1 column per category seen in fit (sorted); unseen categories become all zeros."""

    def fit(self, values) -> "OneHotScratch":
        self.categories_ = sorted(set(values))
        self.index_ = {c: i for i, c in enumerate(self.categories_)}
        return self

    def transform(self, values) -> np.ndarray:
        out = np.zeros((len(values), len(self.categories_)))
        for row, v in enumerate(values):
            j = self.index_.get(v)
            if j is not None:
                out[row, j] = 1.0
        return out


class TargetEncoderScratch:
    """Replace a category by a smoothed mean of the target (the m-estimate).

    enc(c) = (n_c * mean_c + m * global_mean) / (n_c + m)

    Rare categories are pulled toward the global mean; unseen ones get it exactly.
    `fit_transform` uses K-fold cross-fitting so no row is encoded with its own target.
    """

    def __init__(self, m: float = 10.0, n_splits: int = 5, seed: int = 0):
        self.m, self.n_splits, self.seed = m, n_splits, seed

    @staticmethod
    def _table(values: np.ndarray, y: np.ndarray, m: float) -> tuple[dict, float]:
        g = float(np.mean(y))
        stats = pd.DataFrame({"c": values, "y": y}).groupby("c")["y"].agg(["sum", "count"])
        enc = ((stats["sum"] + m * g) / (stats["count"] + m)).to_dict()
        return enc, g

    def fit(self, values, y) -> "TargetEncoderScratch":
        self.encoding_, self.global_mean_ = self._table(np.asarray(values), np.asarray(y, dtype=float), self.m)
        return self

    def transform(self, values) -> np.ndarray:
        return np.array([self.encoding_.get(v, self.global_mean_) for v in values])

    def fit_transform(self, values, y) -> np.ndarray:
        values, y = np.asarray(values), np.asarray(y, dtype=float)
        out = np.empty(len(values))
        folds = np.random.default_rng(self.seed).permutation(len(values)) % self.n_splits
        for k in range(self.n_splits):
            enc, g = self._table(values[folds != k], y[folds != k], self.m)
            out[folds == k] = [enc.get(v, g) for v in values[folds == k]]
        self.fit(values, y)                                     # for later transform calls
        return out


def hash_features(values, n_buckets: int, alternate_sign: bool = True) -> np.ndarray:
    """The hashing trick: column = |h(value)| mod n_buckets, with sign of h if alternate_sign.

    h is 32-bit MurmurHash3 with seed 0, the hash scikit-learn's FeatureHasher uses.
    Python's built-in hash() would not do: it is randomized per process for strings.
    """
    out = np.zeros((len(values), n_buckets))
    for row, v in enumerate(values):
        h = murmurhash3_32(str(v), seed=0, positive=False)
        out[row, abs(h) % n_buckets] += (1.0 if h >= 0 else -1.0) if alternate_sign else 1.0
    return out


def cyclical(values, period: float) -> np.ndarray:
    """Encode a periodic value (month, hour, weekday) as (sin, cos) on the unit circle."""
    angle = 2 * np.pi * np.asarray(values, dtype=float) / period
    return np.column_stack([np.sin(angle), np.cos(angle)])


# ---------- more numeric transforms ----------

def rbf_similarity(x, centers, gamma: float) -> np.ndarray:
    """Gaussian similarity exp(-gamma * ||x - m||^2) of each row of x to each centre m (one column per centre)."""
    x = np.asarray(x, dtype=float)
    centers = np.asarray(centers, dtype=float)
    if x.ndim == 1:
        x = x[:, None]
    if centers.ndim == 1:
        centers = centers[:, None]
    sq = ((x[:, None, :] - centers[None, :, :]) ** 2).sum(axis=2)
    return np.exp(-gamma * sq)


def make_blocks(n: int = 1500, seed: int = 0) -> pd.DataFrame:
    """Synthetic city blocks. The price depends on rooms PER household, not on either count alone."""
    rng = np.random.default_rng(seed)
    households = rng.integers(20, 400, n).astype(float)
    rooms_per_hh = np.clip(rng.normal(5.0, 1.5, n), 2.0, 9.0)
    total_rooms = np.round(households * rooms_per_hh)
    price = 80 + 35 * (total_rooms / households) + rng.normal(0, 25, n)
    return pd.DataFrame({"households": households, "total_rooms": total_rooms, "price": np.round(price, 1)})


def make_building_ages(n: int = 1200, seed: int = 0) -> pd.DataFrame:
    """Building age (a two-peaked feature) and a rent index that is high for both new and historic buildings."""
    rng = np.random.default_rng(seed)
    age = np.where(rng.random(n) < 0.5, rng.normal(8, 4, n), rng.normal(70, 10, n)).clip(0, 120)
    index = 1.0 + 0.9 * np.exp(-((age - 8) ** 2) / (2 * 6**2)) + 0.9 * np.exp(-((age - 70) ** 2) / (2 * 12**2))
    return pd.DataFrame({"age": age, "rent_index": index + rng.normal(0, 0.1, n)})
