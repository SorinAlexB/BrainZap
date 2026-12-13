"""A tiny AutoML: choose a model family and its hyperparameters under a budget (chapter 6.7, Step 12).

AutoML is the combined algorithm selection and hyperparameter optimisation problem (CASH): find
the family A and settings λ that minimise the cross-validated error of A(λ). `automl` searches
four scikit-learn families, each described by a unit cube of hyperparameters that is decoded to
real settings, and scores every trial by cross-validation.

Cost. Real systems budget wall-clock time. To keep results reproducible, each trial here has a
deterministic *cost in units* that mimics how fit time grows (more trees and deeper trees cost
more); the wall time is recorded next to it but never used to decide anything.

Two strategies share the budget:
  "random"  pick a family uniformly, a configuration uniformly in its cube;
  "frugal"  in the spirit of FLAML (Wang et al. 2021): start each family at its cheapest
            configuration, then spend trials where the recent gain per unit cost is highest,
            moving each family's best configuration by random steps, and ignore families that
            fall far behind.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


@dataclass(frozen=True)
class Family:
    name: str
    dim: int                      # number of hyperparameters in the unit cube
    start: tuple[float, ...]      # the cheapest sensible configuration, as a point of the cube


def _decode(family: str, u: np.ndarray) -> tuple[dict, float]:
    """Unit-cube point -> (hyperparameters, cost in units)."""
    if family == "logreg":
        return {"C": float(10 ** (-3 + 5 * u[0]))}, 1.0
    if family == "knn":
        return {"n_neighbors": 1 + int(round(29 * u[0])), "weights": "distance" if u[1] > 0.5 else "uniform"}, 1.0
    if family == "rf":
        n, d = 10 + int(round(190 * u[0])), 2 + int(round(18 * u[1]))
        return {"n_estimators": n, "max_depth": d}, n * d / 100
    if family == "gb":
        n, d = 10 + int(round(190 * u[0])), 1 + int(round(3 * u[2]))
        return {"n_estimators": n, "learning_rate": float(10 ** (-2 + 2 * u[1])), "max_depth": d}, n * d / 50
    raise ValueError(family)


def build(family: str, params: dict, seed: int = 0):
    if family == "logreg":
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, **params))
    if family == "knn":
        return make_pipeline(StandardScaler(), KNeighborsClassifier(**params))
    if family == "rf":
        return RandomForestClassifier(random_state=seed, n_jobs=1, **params)
    if family == "gb":
        return GradientBoostingClassifier(random_state=seed, **params)
    raise ValueError(family)


FAMILIES = {
    "logreg": Family("logreg", 1, (0.5,)),
    "knn": Family("knn", 2, (0.15, 0.0)),
    "rf": Family("rf", 2, (0.0, 0.2)),
    "gb": Family("gb", 3, (0.0, 0.7, 0.0)),
}


@dataclass
class Trial:
    family: str
    params: dict
    error: float
    cost: float
    seconds: float


@dataclass
class _State:
    u: np.ndarray                 # best point so far
    error: float = np.inf
    trials: int = 0
    spent: float = 0.0
    gain: float = 1.0             # recent improvement of this family's best error
    step: float = 0.3


@dataclass
class SearchResult:
    trials: list[Trial] = field(default_factory=list)
    spent: float = 0.0

    @property
    def best(self) -> Trial:
        return min(self.trials, key=lambda t: (t.error, t.cost))

    def leaderboard(self, k: int = 5) -> list[Trial]:
        return sorted(self.trials, key=lambda t: (t.error, t.cost))[:k]

    def best_by_family(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for t in self.trials:
            out[t.family] = min(out.get(t.family, np.inf), t.error)
        return out

    def counts(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for t in self.trials:
            out[t.family] = out.get(t.family, 0) + 1
        return out


def _evaluate(family: str, u: np.ndarray, X, y, cv: int, seed: int) -> Trial:
    params, cost = _decode(family, u)
    t0 = time.perf_counter()
    folds = StratifiedKFold(cv, shuffle=True, random_state=seed)
    score = cross_val_score(build(family, params, seed), X, y, cv=folds).mean()
    return Trial(family, params, 1.0 - float(score), cost, time.perf_counter() - t0)


def automl(X, y, budget: float, strategy: str = "frugal", seed: int = 0, cv: int = 3,
           max_fits: int | None = None, families: tuple[str, ...] = ("logreg", "knn", "rf", "gb"),
           margin: float = 0.05, min_trials: int = 3) -> SearchResult:
    """Search under a budget of cost units (and optionally a maximum number of trials).

    A trial whose cost does not fit in the remaining budget is not run. Returns every trial.
    `margin`: a frugal search ignores a family whose best error is more than `margin` above the best,
    but only once the family has had `min_trials` trials (its cheapest configuration may be a poor judge).
    """
    rng = np.random.default_rng(seed)
    result = SearchResult()
    states = {f: _State(np.array(FAMILIES[f].start, dtype=float)) for f in families}
    misses = 0

    def room() -> bool:
        return max_fits is None or len(result.trials) < max_fits

    while room() and misses < 50:
        if strategy == "random":
            fam = families[int(rng.integers(len(families)))]
            u = rng.random(FAMILIES[fam].dim)
        elif strategy == "frugal":
            fresh = [f for f in families if states[f].trials == 0]
            if fresh:                                         # first the cheapest configuration of each family
                fam = fresh[0]
                u = states[fam].u.copy()
            else:
                best = min(s.error for s in states.values())
                live = [f for f in families if states[f].trials < min_trials or states[f].error <= best + margin]
                fam = max(live, key=lambda f: (states[f].gain + 1e-3) / (states[f].spent / states[f].trials))
                s = states[fam]
                u = np.clip(s.u + s.step * rng.normal(size=s.u.shape), 0.0, 1.0)
        else:
            raise ValueError(f"unknown strategy {strategy!r}")
        _, cost = _decode(fam, u)
        if result.spent + cost > budget:
            misses += 1
            if strategy == "frugal" and states[fam].trials:
                states[fam].gain *= 0.5                       # too expensive to follow: look elsewhere
            continue
        misses = 0
        trial = _evaluate(fam, u, X, y, cv, seed)
        result.trials.append(trial)
        result.spent += trial.cost
        s = states[fam]
        s.trials += 1
        s.spent += trial.cost
        if trial.error < s.error:
            s.gain = s.error - trial.error if np.isfinite(s.error) else 1.0
            s.error, s.u = trial.error, u
        else:
            s.gain *= 0.7
            s.step = max(0.05, s.step * 0.9)
    return result
