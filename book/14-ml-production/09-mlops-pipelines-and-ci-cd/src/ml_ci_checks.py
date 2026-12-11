"""Tests and gates for ML code in CI: data checks, behavioural tests, metric
gates, retraining triggers and release strategies (canary, shadow). Chapter 14.9."""
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Callable

import numpy as np
import pandas as pd


# ----------------------------------------------------------- data validation

def check_schema(df: pd.DataFrame, schema: dict[str, dict]) -> list[str]:
    """Return a list of human-readable violations (empty list = valid).

    `schema` maps column -> {"kind": "number" | "string", "min": x, "max": y,
    "nullable": bool (default False), "allowed": set of values}."""
    problems: list[str] = []
    for col, rule in schema.items():
        if col not in df.columns:
            problems.append(f"{col}: missing column")
            continue
        s = df[col]
        nulls = int(s.isna().sum())
        if nulls and not rule.get("nullable", False):
            problems.append(f"{col}: {nulls} null values")
        s = s.dropna()
        kind = rule.get("kind")
        if kind == "number" and not pd.api.types.is_numeric_dtype(s):
            problems.append(f"{col}: expected numbers, got {s.dtype}")
            continue
        if kind == "string" and not (pd.api.types.is_string_dtype(s) or s.dtype == object):
            problems.append(f"{col}: expected strings, got {s.dtype}")
            continue
        if "min" in rule and (s < rule["min"]).any():
            problems.append(f"{col}: {int((s < rule['min']).sum())} values below {rule['min']}")
        if "max" in rule and (s > rule["max"]).any():
            problems.append(f"{col}: {int((s > rule['max']).sum())} values above {rule['max']}")
        if "allowed" in rule:
            bad = set(s.unique()) - set(rule["allowed"])
            if bad:
                problems.append(f"{col}: unexpected values {sorted(map(str, bad))}")
    extra = [c for c in df.columns if c not in schema]
    if extra:
        problems.append(f"unexpected columns: {extra}")
    return problems


def split_overlap(train_ids, test_ids) -> int:
    """Number of identifiers that appear in both train and test (leakage)."""
    return len(set(train_ids) & set(test_ids))


# ------------------------------------------------------- behavioural tests

def invariance_flip_rate(predict: Callable[[np.ndarray], np.ndarray], X: np.ndarray,
                         perturb: Callable[[np.ndarray], np.ndarray]) -> float:
    """Share of rows whose predicted label changes after a perturbation that
    should not matter (an invariance test)."""
    return float(np.mean(predict(X) != predict(perturb(X))))


def directional_rate(predict_proba: Callable[[np.ndarray], np.ndarray], X: np.ndarray,
                     column: int, delta: float, expect: str) -> float:
    """Share of rows whose positive-class probability moves in the expected
    direction ("up" or "down") when feature `column` increases by `delta`
    (a directional expectation test). Ties count as failures."""
    X2 = X.copy()
    X2[:, column] = X2[:, column] + delta
    diff = predict_proba(X2) - predict_proba(X)
    return float(np.mean(diff > 0 if expect == "up" else diff < 0))


def can_overfit_tiny_batch(make_model: Callable, X: np.ndarray, y: np.ndarray, n: int = 20) -> bool:
    """Sanity test for any trainable model: it must be able to fit n training
    examples perfectly. If it cannot, there is a bug in the model or the labels."""
    model = make_model().fit(X[:n], y[:n])
    return bool(np.mean(model.predict(X[:n]) == y[:n]) == 1.0)


# ------------------------------------------------------------------- gates

def performance_gate(new: float, baseline: float, min_delta: float = 0.0) -> bool:
    """Pass only if the new score is at least baseline + min_delta."""
    return new >= baseline + min_delta


def slice_gate(new: dict[str, float], baseline: dict[str, float], tolerance: float) -> list[str]:
    """Slices whose score dropped by more than `tolerance` against the baseline
    (an overall gain can hide a collapse on one group). Missing slices count as failed."""
    return sorted(s for s, b in baseline.items() if new.get(s, -math.inf) < b - tolerance)


def paired_bootstrap_gain(correct_new: np.ndarray, correct_old: np.ndarray, n_boot: int = 2000,
                          seed: int = 0) -> tuple[float, float, float]:
    """Accuracy gain of new over old on the same test rows, with a 95% percentile
    bootstrap interval from resampling rows (paired, so each row keeps both outcomes)."""
    rng = np.random.default_rng(seed)
    diff = correct_new.astype(float) - correct_old.astype(float)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    boots = diff[idx].mean(axis=1)
    return float(diff.mean()), float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))


# --------------------------------------------------- continuous training

@dataclass
class RetrainPolicy:
    """When to trigger a training run. Any single reason is enough."""
    psi_threshold: float = 0.25
    max_age_days: float = 30.0
    min_new_labeled_rows: int = 10_000
    max_metric_drop: float = 0.03

    def decide(self, psi: float, age_days: float, new_labeled_rows: int, metric_drop: float
               ) -> tuple[bool, list[str]]:
        reasons = []
        if psi > self.psi_threshold:
            reasons.append(f"drift: PSI {psi:.2f} > {self.psi_threshold}")
        if age_days > self.max_age_days:
            reasons.append(f"schedule: model is {age_days:.0f} days old")
        if new_labeled_rows >= self.min_new_labeled_rows:
            reasons.append(f"data: {new_labeled_rows} new labeled rows")
        if metric_drop > self.max_metric_drop:
            reasons.append(f"quality: metric fell by {metric_drop:.3f}")
        return bool(reasons), reasons


# ------------------------------------------------------ release strategies

def canary_route(request_id: str, fraction: float) -> str:
    """Deterministically send `fraction` of request ids to the "canary" model and
    the rest to "stable". The same id always gets the same answer."""
    bucket = int(hashlib.sha256(request_id.encode()).hexdigest()[:8], 16) / 0x100000000
    return "canary" if bucket < fraction else "stable"


def shadow_agreement(stable_pred: np.ndarray, shadow_pred: np.ndarray) -> float:
    """Share of requests where a shadow model (which sees live traffic but whose
    answers are never returned to users) agrees with the stable model."""
    return float(np.mean(stable_pred == shadow_pred))


def canary_rollout(error_stable: float, error_canary: float, stages: list[float],
                   total_requests: int, z_limit: float = 2.326, seed: int = 0) -> tuple[str, list[dict]]:
    """Simulate a staged rollout (stages are fractions strictly between 0 and 1;
    the full rollout happens after the last stage passes). At each stage the canary serves `fraction` of
    `total_requests`; we compare its observed error rate with the stable model's
    using a one-sided two-proportion z-test and roll back if z > z_limit
    (2.326 is the 1% one-sided normal quantile). Returns ("promoted" or
    "rolled back at <fraction>", per-stage log)."""
    rng = np.random.default_rng(seed)
    log = []
    for frac in stages:
        if not 0 < frac < 1:
            raise ValueError("stage fractions must be strictly between 0 and 1")
        n_c = max(1, int(total_requests * frac))
        n_s = total_requests - n_c
        e_c = rng.binomial(n_c, error_canary) / n_c
        e_s = rng.binomial(n_s, error_stable) / n_s
        pooled = (e_c * n_c + e_s * n_s) / (n_c + n_s)
        se = math.sqrt(max(pooled * (1 - pooled), 1e-12) * (1 / n_c + 1 / n_s))
        z = (e_c - e_s) / se
        log.append({"fraction": frac, "canary_n": n_c, "canary_error": round(e_c, 4),
                    "stable_error": round(e_s, 4), "z": round(z, 2)})
        if z > z_limit:
            return f"rolled back at {frac:.0%}", log
    return "promoted", log
