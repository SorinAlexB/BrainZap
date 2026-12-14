"""Continued Model Evaluation: a prediction log, late labels, drift triggers, retraining cadence (chapter 15.22)."""
from __future__ import annotations

import sqlite3

import numpy as np
from sklearn.linear_model import LogisticRegression


def open_log() -> sqlite3.Connection:
    """In-memory prediction log. `preds` is written at serving time; `labels` arrives later and is joined by id."""
    con = sqlite3.connect(":memory:")
    con.execute("CREATE TABLE preds (id INTEGER PRIMARY KEY, model_version TEXT, day INTEGER, prob REAL)")
    con.execute("CREATE TABLE labels (id INTEGER PRIMARY KEY, label INTEGER)")
    return con


def log_predictions(con: sqlite3.Connection, ids, version: str, days, probs) -> None:
    con.executemany("INSERT INTO preds VALUES (?, ?, ?, ?)", [(int(i), version, int(d), float(p)) for i, d, p in zip(ids, days, probs)])


def log_labels(con: sqlite3.Connection, ids, labels) -> None:
    con.executemany("INSERT INTO labels VALUES (?, ?)", [(int(i), int(l)) for i, l in zip(ids, labels)])


def weekly_accuracy(con: sqlite3.Connection) -> list[tuple[str, int, int, float]]:
    """(model version, week, number of labelled predictions, accuracy at threshold 0.5). Predictions whose label
    has not arrived yet are left out by the inner join, not counted as wrong."""
    rows = con.execute("""
        SELECT p.model_version, p.day / 7 AS week, COUNT(*) AS n,
               AVG(CASE WHEN (p.prob >= 0.5) = (l.label = 1) THEN 1.0 ELSE 0.0 END) AS acc
        FROM preds p JOIN labels l ON l.id = p.id
        GROUP BY p.model_version, week ORDER BY p.model_version, week""").fetchall()
    return [(v, int(w), int(n), float(a)) for v, w, n, a in rows]


def first_alarm(weekly_metric: np.ndarray, baseline: float, tolerance: float) -> int | None:
    """Index of the first week whose metric is below baseline - tolerance, or None."""
    below = np.flatnonzero(np.asarray(weekly_metric) < baseline - tolerance)
    return int(below[0]) if len(below) else None


def make_drifting_data(n: int, angle_deg: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Two features, a label that is the side of a line whose direction is `angle_deg`, plus label noise."""
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, 2))
    a = np.radians(angle_deg)
    score = x[:, 0] * np.cos(a) + x[:, 1] * np.sin(a)
    return x, (score + 0.4 * rng.normal(size=n) > 0).astype(int)


def decay_curve(months: int = 12, total_angle: float = 60.0, n_eval: int = 6000, seed: int = 0) -> np.ndarray:
    """Train on month 0 data and score the frozen model on every later month; the boundary rotates a little each month.

    Returns accuracy for months 0..months (index 0 is the held-out accuracy on the training distribution).
    """
    x0, y0 = make_drifting_data(6000, 0.0, seed)
    model = LogisticRegression().fit(x0, y0)
    out = []
    for m in range(months + 1):
        xm, ym = make_drifting_data(n_eval, total_angle * m / months, seed + 1 + m)
        out.append(float(model.score(xm, ym)))
    return np.array(out)


def retrain_interval(accuracy_by_month: np.ndarray, tolerated_drop: float) -> int | None:
    """First month at which the frozen model has lost more than `tolerated_drop` of its month-0 accuracy;
    retrain no later than the month before. None if it never does."""
    below = np.flatnonzero(accuracy_by_month < accuracy_by_month[0] - tolerated_drop)
    return int(below[0]) if len(below) else None


def simulate_intervention(n: int = 200_000, holdout: float = 0.1, discount_effect: float = 0.6, seed: int = 0) -> dict[str, float]:
    """A churn model flags customers with predicted risk above 0.5; flagged customers are offered a discount that cuts
    their chance of churning by `discount_effect` (a share), except a random `holdout` of flagged customers (the control).

    Returns the true churn rate of the flagged customers without any treatment, the rate observed among all flagged
    customers, and the rate observed among the control group.
    """
    rng = np.random.default_rng(seed)
    risk = rng.beta(2, 3, n)                          # the churn probability the model predicts (and that is true)
    flagged = risk > 0.5
    control = flagged & (rng.random(n) < holdout)
    treated = flagged & ~control
    p_churn = np.where(treated, risk * (1 - discount_effect), risk)
    churned = rng.random(n) < p_churn
    return {"untreated_truth": float(risk[flagged].mean()),
            "observed_among_flagged": float(churned[flagged].mean()),
            "observed_in_control": float(churned[control].mean()),
            "n_flagged": int(flagged.sum()), "n_control": int(control.sum())}
