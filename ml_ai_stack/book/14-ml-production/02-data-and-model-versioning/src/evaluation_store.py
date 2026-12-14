"""A logical model, model templates, versions and an evaluation store (chapter 14.2, step 7).

logical model  = the business problem ("will this customer cancel?")
model template = feature set + preprocessing + algorithm (+ fixed hyperparameters)
version        = a template trained on one dataset (identified by its digest)

The evaluation store scores EVERY version on the SAME dataset and refuses to compare versions whose feature
schema the dataset cannot supply, so a ranking never mixes different inputs.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import roc_auc_score


def dataset_digest(X: pd.DataFrame, y) -> str:
    """Content digest of a labelled dataset: column names, values and labels."""
    h = hashlib.sha256()
    h.update("|".join(map(str, X.columns)).encode())
    h.update(np.ascontiguousarray(X.to_numpy(dtype=float)).tobytes())
    h.update(np.ascontiguousarray(np.asarray(y)).tobytes())
    return h.hexdigest()[:12]


@dataclass(frozen=True)
class Template:
    """Feature set + preprocessing + algorithm. Immutable: change anything and it is a new template."""
    name: str
    features: tuple[str, ...]
    make_estimator: Callable[[], object] = field(compare=False, repr=False)


@dataclass
class Version:
    version_id: str
    template: Template
    train_digest: str
    estimator: object = field(repr=False)


class EvaluationStore:
    def __init__(self, logical_model: str):
        self.logical_model = logical_model
        self.templates: dict[str, Template] = {}
        self.versions: dict[str, Version] = {}
        self.rows: list[dict] = []           # one row per (version, dataset, time): the history
        self.refusals: list[dict] = []

    def add_template(self, template: Template) -> None:
        if template.name in self.templates:
            raise ValueError(f"template {template.name!r} exists; templates are immutable, create a new name")
        self.templates[template.name] = template

    def train_version(self, template_name: str, X: pd.DataFrame, y) -> str:
        t = self.templates[template_name]
        missing = [c for c in t.features if c not in X.columns]
        if missing:
            raise ValueError(f"training data lacks features {missing} required by template {t.name!r}")
        n = 1 + sum(v.template.name == t.name for v in self.versions.values())
        vid = f"{t.name}/v{n}"
        est = clone(t.make_estimator()).fit(X[list(t.features)], y)
        self.versions[vid] = Version(vid, t, dataset_digest(X, y), est)
        return vid

    def evaluate_all(self, dataset_name: str, X: pd.DataFrame, y, when: str) -> list[dict]:
        """Score every version on this dataset. A version whose features are not all in X is refused (and recorded)."""
        digest = dataset_digest(X, y)
        out = []
        for vid, v in self.versions.items():
            missing = [c for c in v.template.features if c not in X.columns]
            if missing:
                self.refusals.append({"version": vid, "dataset": dataset_name, "missing": missing})
                continue
            p = v.estimator.predict_proba(X[list(v.template.features)])[:, 1]
            row = {"version": vid, "template": v.template.name, "dataset": dataset_name, "dataset_digest": digest,
                   "when": when, "auc": round(float(roc_auc_score(y, p)), 3),
                   "accuracy": round(float(np.mean((p > 0.5) == np.asarray(y))), 3)}
            self.rows.append(row)
            out.append(row)
        return out

    def ranking(self, dataset_name: str, when: str, metric: str = "auc") -> list[tuple[str, float]]:
        """Versions ordered best first on one dataset and time; every row must share one dataset digest."""
        rows = [r for r in self.rows if r["dataset"] == dataset_name and r["when"] == when]
        if len({r["dataset_digest"] for r in rows}) > 1:
            raise ValueError("rows come from different dataset contents; they are not comparable")
        return [(r["version"], r[metric]) for r in sorted(rows, key=lambda r: -r[metric])]

    def history(self, version_id: str, metric: str = "auc") -> list[tuple[str, str, float]]:
        """(when, dataset, metric) for one version over time."""
        return [(r["when"], r["dataset"], r[metric]) for r in self.rows if r["version"] == version_id]
