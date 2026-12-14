"""Reproducibility patterns: Transform, Repeatable Splitting, Feature Store, Model Versioning (chapter 15.15)."""
from __future__ import annotations

import json
from bisect import bisect_right
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from mlpat_representation import stable_hash


# ----------------------------------------------------------------- Transform

@dataclass
class StandardizeTransform:
    """Per-column standardisation whose parameters are stored, so serving reuses the training values."""
    mean: list[float] = field(default_factory=list)
    std: list[float] = field(default_factory=list)

    def fit(self, X: np.ndarray) -> "StandardizeTransform":
        self.mean = X.mean(axis=0).tolist()
        self.std = X.std(axis=0).tolist()
        return self

    def apply(self, X: np.ndarray) -> np.ndarray:
        return (X - np.array(self.mean)) / np.array(self.std)

    def to_json(self) -> str:
        return json.dumps({"mean": self.mean, "std": self.std})

    @staticmethod
    def from_json(s: str) -> "StandardizeTransform":
        d = json.loads(s)
        return StandardizeTransform(d["mean"], d["std"])


# ----------------------------------------------------------------- Repeatable Splitting

def split_of(key: str, train: int = 80, val: int = 10) -> str:
    """Split name for a row, from a hash of its key alone (percentile 0-99: train, then val, then test)."""
    r = stable_hash(key, 100)
    return "train" if r < train else "val" if r < train + val else "test"


# ----------------------------------------------------------------- Feature Store

class FeatureStore:
    """Append-only log of (entity, timestamp, value) with point-in-time lookup."""

    def __init__(self) -> None:
        self._log: dict[str, list[tuple[float, float]]] = {}

    def write(self, entity: str, ts: float, value: float) -> None:
        rows = self._log.setdefault(entity, [])
        rows.append((ts, value))
        rows.sort()

    def latest(self, entity: str) -> float | None:
        """What an online lookup returns now: the newest value."""
        rows = self._log.get(entity)
        return rows[-1][1] if rows else None

    def as_of(self, entity: str, ts: float) -> float | None:
        """The newest value written at or before `ts` (None when there is none yet)."""
        rows = self._log.get(entity, [])
        i = bisect_right([t for t, _ in rows], ts)
        return rows[i - 1][1] if i else None


# ----------------------------------------------------------------- Model Versioning

class ModelRegistry:
    """Several live versions of a model behind one name, with pinning and a weighted split."""

    def __init__(self) -> None:
        self.versions: dict[str, Callable] = {}
        self.weights: dict[str, float] = {}

    def register(self, version: str, model: Callable) -> None:
        self.versions[version] = model

    def set_traffic(self, weights: dict[str, float]) -> None:
        """Share of requests per version; must name registered versions and sum to 1."""
        if set(weights) - set(self.versions) or abs(sum(weights.values()) - 1) > 1e-9:
            raise ValueError("weights must cover registered versions and sum to 1")
        self.weights = dict(weights)

    def route(self, request_id: str) -> str:
        """Deterministic choice of version: the same request id always goes to the same version.

        The "route:" prefix is a salt: split membership and traffic assignment must use different hashes of a key."""
        u = stable_hash("route:" + request_id, 10_000) / 10_000   # own salt: independent of the split hash
        acc = 0.0
        for v, w in self.weights.items():
            acc += w
            if u < acc:
                return v
        return list(self.weights)[-1]

    def predict(self, x, request_id: str, pinned: str | None = None):
        """Return (version used, prediction). A client may pin a version for backward compatibility."""
        v = pinned or self.route(request_id)
        return v, self.versions[v](x)
