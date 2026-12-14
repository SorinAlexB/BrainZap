"""The importable logic behind the command line: train, save, load, predict.

The command line stays thin and calls these functions, so a notebook, a test or a web service
can call them too.
"""
from __future__ import annotations

import csv
import math
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def make_demo_csv(path: str | Path, n: int = 300, seed: int = 0) -> Path:
    """Write a synthetic CSV of (weight_kg, height_cm): height rises about 0.35 cm per kg, with noise."""
    rng = np.random.default_rng(seed)
    weight = rng.normal(75, 12, size=n).round(1)
    height = (170 + 0.35 * (weight - 75) + rng.normal(0, 5, size=n)).round(1)
    path = Path(path)
    with path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["weight", "height"])
        w.writerows(zip(weight, height))
    return path


def read_xy(csv_path: str | Path, target: str) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Read a numeric CSV; return (features, target, feature names). Raises ValueError on a bad file."""
    with Path(csv_path).open(newline="") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise ValueError("the file has no data rows")
    if target not in rows[0]:
        raise ValueError(f"no column named {target!r}; columns are {list(rows[0])}")
    names = [c for c in rows[0] if c != target]
    try:
        X = np.array([[float(r[c]) for c in names] for r in rows])
        y = np.array([float(r[target]) for r in rows])
    except ValueError as e:
        raise ValueError(f"non-numeric value in the data: {e}") from None
    return X, y, names


def retrain(csv_path: str | Path, target: str, model_path: str | Path, alpha: float = 1.0) -> dict:
    """Fit scaler + ridge on a CSV and save both together as one Pipeline. Returns a small summary."""
    X, y, names = read_xy(csv_path, target)
    model = Pipeline([("scale", StandardScaler()), ("ridge", Ridge(alpha=alpha))]).fit(X, y)
    joblib.dump({"model": model, "features": names, "target": target}, model_path)
    return {"rows": len(y), "features": names, "target": target, "r2": float(model.score(X, y))}


def load_model(model_path: str | Path) -> dict:
    """Load what `retrain` saved. Only load model files you made or trust: joblib files are pickles."""
    path = Path(model_path)
    if not path.exists():
        raise FileNotFoundError(f"model file not found: {path}")
    return joblib.load(path)


def predict(bundle: dict, values: list[float]) -> float:
    """Predict from one row of feature values, in the order of bundle['features']."""
    if len(values) != len(bundle["features"]):
        raise ValueError(f"expected {len(bundle['features'])} values for {bundle['features']}, got {len(values)}")
    if not all(math.isfinite(v) for v in values):
        raise ValueError("values must be finite numbers")
    return float(bundle["model"].predict(np.array([values]))[0])


def predict_refit_buggy(training_X: np.ndarray, training_y: np.ndarray, values: list[float], alpha: float = 1.0) -> float:
    """The counter-example: the ridge saw scaled features in training, but at prediction time a new
    StandardScaler is fitted on the single input row. That row has mean equal to itself and zero
    spread, so every scaled input is 0 and every prediction is the model's intercept."""
    scaler = StandardScaler().fit(training_X)
    ridge = Ridge(alpha=alpha).fit(scaler.transform(training_X), training_y)
    row = np.array([values], dtype=float)
    wrong = StandardScaler().fit_transform(row)
    return float(ridge.predict(wrong)[0])
