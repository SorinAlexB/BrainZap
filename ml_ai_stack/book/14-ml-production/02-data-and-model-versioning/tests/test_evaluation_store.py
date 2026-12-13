"""Tests for 14.2 step 7: templates, versions and the evaluation store."""
import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression

from evaluation_store import EvaluationStore, Template, dataset_digest


def world(n, seed, new):
    r = np.random.default_rng(seed)
    X = pd.DataFrame({"tenure": r.normal(size=n), "usage": r.normal(size=n), "support_calls": r.normal(size=n)})
    z = (0.5 * X.tenure + 1.2 * X.usage + 1.0 * X.support_calls) if new else (1.2 * X.tenure + 0.3 * X.usage)
    return X, (r.random(n) < 1 / (1 + np.exp(-z))).astype(int)


@pytest.fixture
def store():
    s = EvaluationStore("churn")
    s.add_template(Template("basic", ("tenure", "usage"), lambda: LogisticRegression()))
    s.add_template(Template("with_support", ("tenure", "usage", "support_calls"), lambda: LogisticRegression()))
    s.train_version("basic", *world(2000, 0, False))
    s.train_version("basic", *world(2000, 1, True))
    s.train_version("with_support", *world(2000, 1, True))
    return s


def test_version_ids_count_per_template(store):
    assert list(store.versions) == ["basic/v1", "basic/v2", "with_support/v1"]


def test_ranking_changes_between_old_and_recent_data(store):
    store.evaluate_all("old", *world(1500, 2, False), when="t0")
    store.evaluate_all("recent", *world(1500, 3, True), when="t1")
    assert store.ranking("old", "t0")[0][0] == "basic/v1"
    assert store.ranking("recent", "t1")[0][0] == "with_support/v1"
    assert store.ranking("recent", "t1")[-1][0] == "basic/v1"


def test_schema_mismatch_is_refused_not_scored(store):
    X, y = world(800, 4, True)
    rows = store.evaluate_all("legacy", X[["tenure", "usage"]], y, when="t2")
    assert {r["version"] for r in rows} == {"basic/v1", "basic/v2"}
    assert store.refusals == [{"version": "with_support/v1", "dataset": "legacy", "missing": ["support_calls"]}]


def test_all_rows_of_one_evaluation_share_one_dataset_digest(store):
    X, y = world(800, 5, True)
    rows = store.evaluate_all("d", X, y, when="t3")
    assert len({r["dataset_digest"] for r in rows}) == 1 and rows[0]["dataset_digest"] == dataset_digest(X, y)


def test_ranking_refuses_mixed_dataset_contents(store):
    store.evaluate_all("d", *world(500, 6, True), when="t")
    store.evaluate_all("d", *world(500, 7, True), when="t")          # same name, different content
    with pytest.raises(ValueError):
        store.ranking("d", "t")


def test_templates_are_immutable_and_training_checks_features(store):
    with pytest.raises(ValueError):
        store.add_template(Template("basic", ("tenure",), lambda: LogisticRegression()))
    X, y = world(300, 8, False)
    with pytest.raises(ValueError):
        store.train_version("with_support", X[["tenure", "usage"]], y)


def test_digest_changes_with_one_label():
    X, y = world(200, 9, False)
    y2 = y.copy(); y2[0] = 1 - y2[0]
    assert dataset_digest(X, y) != dataset_digest(X, y2) and dataset_digest(X, y) == dataset_digest(X.copy(), y.copy())


def test_solution_winners_reports_best_and_margin(store):
    from versioning_solutions import winners
    out = winners(store, {"old": (*world(1500, 2, False), "t0"), "recent": (*world(1500, 3, True), "t1")})
    assert out["old"]["best"] == "basic/v1" and out["recent"]["best"] == "with_support/v1"
    assert out["recent"]["margin"] > 0.05
