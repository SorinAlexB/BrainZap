"""Builds a small trained model, its metrics and a model card for the chapter 14.10 demo."""
from __future__ import annotations

import hashlib
from typing import Any

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def data():
    X, y = load_breast_cancer(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    return Xtr, Xte, ytr, yte


def data_digest(X: np.ndarray, y: np.ndarray) -> str:
    h = hashlib.sha256()
    h.update(np.ascontiguousarray(X).tobytes())
    h.update(np.ascontiguousarray(y).tobytes())
    return h.hexdigest()[:16]


def train_model(C: float, seed: int = 0):
    Xtr, Xte, ytr, yte = data()
    model = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=1000, random_state=seed))
    return model.fit(Xtr, ytr)


def evaluate(model) -> dict[str, Any]:
    """Overall metrics and per-group metrics. Group = tumour size (mean radius below or above the
    training median), a stand-in for the sensitive or business-relevant slices of a real model."""
    Xtr, Xte, ytr, yte = data()
    pred = model.predict(Xte)
    cut = np.median(Xtr[:, 0])
    groups = {"mean_radius_below_median": Xte[:, 0] < cut, "mean_radius_above_median": Xte[:, 0] >= cut}
    by_group = {}
    for g, m in groups.items():
        by_group[g] = {"n": int(m.sum()), "n_malignant": int((yte[m] == 0).sum()), "accuracy": round(float(accuracy_score(yte[m], pred[m])), 4),
                       "recall_benign": round(float(recall_score(yte[m], pred[m], pos_label=1)), 4),
                       "recall_malignant": round(float(recall_score(yte[m], pred[m], pos_label=0)), 4)}
    overall = {"accuracy": round(float(accuracy_score(yte, pred)), 4),
               "recall_malignant": round(float(recall_score(yte, pred, pos_label=0)), 4)}
    overall["worst_group_recall_malignant"] = min(v["recall_malignant"] for v in by_group.values())
    return {"overall": overall, "by_group": by_group}


def make_card(name: str, version: int, owner: str, ev: dict[str, Any], digest: str, C: float) -> dict[str, Any]:
    return {
        "model_details": {"name": name, "version": version, "owner": owner, "date": "2026-03-02",
                          "model_type": f"standardised logistic regression, C={C}", "license": "internal use only",
                          "contact": f"{owner}@example.com"},
        "intended_use": {"primary_uses": ["teaching demo of a governed release process"],
                         "out_of_scope": ["any real clinical decision"]},
        "factors": {"groups": ["tumour size bucket (mean radius below/above training median)"],
                    "environment": ["tabular features from the scikit-learn breast cancer dataset"]},
        "metrics": {"performance_measures": ["accuracy", "recall for the malignant class"],
                    "decision_threshold": 0.5},
        "evaluation_data": {"dataset": "30% stratified hold-out of the breast cancer dataset (171 rows)",
                            "preprocessing": "standardisation fitted on the training split"},
        "training_data": {"dataset": "70% stratified split of the breast cancer dataset (398 rows)", "digest": digest},
        "quantitative_analyses": {"overall": ev["overall"], "by_group": ev["by_group"]},
        "ethical_considerations": {"risks": ["missed malignant cases are the costly error"],
                                   "mitigations": ["gate on worst-group recall for the malignant class"]},
        "caveats": {"known_limitations": ["small dataset", "groups are a stand-in for real sensitive attributes"],
                    "recommendations": ["not for use outside this demo"]},
    }
