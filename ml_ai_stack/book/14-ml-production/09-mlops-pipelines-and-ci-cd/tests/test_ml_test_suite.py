"""Tests for chapter 14.9, step 11: the named-dataset suite, latency assertions, stability and churn."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ml_test_suite import Case, failing_datasets, latency_check, max_output_change, prediction_churn, run_suite  # noqa: E402


def _frame(n, seed):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    return X, (X["a"] + 0.5 * X["b"] > 0).astype(int).to_numpy()


def test_runner_names_the_failing_dataset_and_keeps_going():
    X, y = _frame(400, 0)
    model = make_pipeline(ColumnTransformer([("n", StandardScaler(), ["a", "b"])]), LogisticRegression()).fit(X, y)
    Xbad = X.copy()
    Xbad["a"] = "oops"                                   # makes scoring raise
    cases = [Case("base_case", X, y, 0.8), Case("broken_input", Xbad, y, 0.8), Case("flipped", X, 1 - y, 0.8)]
    report = run_suite(model.predict, cases)
    assert [r["status"] for r in report] == ["pass", "ERROR", "FAIL"]
    assert failing_datasets(report) == ["broken_input", "flipped"]
    assert "detail" in report[1] and report[1]["accuracy"] is None


def test_all_pass_gives_empty_failing_list():
    X, y = _frame(300, 1)
    model = LogisticRegression().fit(X, y)
    assert failing_datasets(run_suite(model.predict, [Case("base_case", X, y, 0.7)])) == []


def test_latency_check_bounds():
    rows = list(range(30))
    ok = latency_check(lambda r: r * 2, rows, mean_bound_ms=50.0, tail_bound_ms=50.0, max_tail_share=0.1)
    assert ok["ok"] and ok["tail_share"] == 0.0
    import time
    slow = latency_check(lambda r: time.sleep(0.003), rows[:10], mean_bound_ms=1.0, tail_bound_ms=1.0, max_tail_share=0.1)
    assert not slow["ok"] and slow["tail_share"] == 1.0


def test_perturbation_is_larger_for_a_tree_than_for_a_linear_model():
    X, y = make_classification(1200, n_features=8, n_informative=4, flip_y=0.05, random_state=0)
    tree = DecisionTreeClassifier(random_state=0).fit(X, y)
    lin = LogisticRegression(max_iter=500).fit(X, y)
    assert max_output_change(tree.predict_proba, X, 0.001) > 0.5
    assert max_output_change(lin.predict_proba, X, 0.001) < 0.01


def test_churn_of_a_tree_exceeds_churn_of_logistic_regression():
    X, y = make_classification(1500, n_features=10, n_informative=4, flip_y=0.08, random_state=1)
    args = (X[:1000], y[:1000], X[1000:])
    tree = prediction_churn(lambda: DecisionTreeClassifier(random_state=0), *args, n_pairs=4)
    lin = prediction_churn(lambda: LogisticRegression(max_iter=500), *args, n_pairs=4)
    assert tree > lin and 0.0 <= lin < tree <= 1.0


def test_churn_is_deterministic_for_a_seed():
    X, y = make_classification(600, n_features=6, random_state=2)
    mk = lambda: DecisionTreeClassifier(random_state=0)
    assert prediction_churn(mk, X[:400], y[:400], X[400:], n_pairs=3, seed=5) == prediction_churn(mk, X[:400], y[:400], X[400:], n_pairs=3, seed=5)


def test_solution_diagnose_maps_statuses_to_causes():
    from pipeline_ci_solutions import diagnose
    report = [{"dataset": "base_case", "status": "pass", "accuracy": 0.9, "bound": 0.6},
              {"dataset": "missing_values", "status": "ERROR", "accuracy": None, "bound": 0.7, "detail": "ValueError: nan"},
              {"dataset": "recent_window", "status": "FAIL", "accuracy": 0.58, "bound": 0.7},
              {"dataset": "extreme_values", "status": "FAIL", "accuracy": 0.5, "bound": 0.7},
              {"dataset": "base_case", "status": "FAIL", "accuracy": 0.4, "bound": 0.6}]
    d = diagnose(report)
    assert len(d) == 4 and "preprocessing" in d[0] and "drift" in d[1] and "robust" in d[2] and "artifact" in d[3]
    assert diagnose(report[:1]) == []
