import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import cohen_kappa_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.inter_rater import fleiss_kappa as sm_fleiss_kappa

from data_quality import (COUNTRY_CODES, Check, confident_joint, failing_rows, find_label_issues,
                          flip_labels, fleiss_kappa, in_range, in_set, infer_schema, make_tables,
                          matches, majority_vote, not_null, ratings_to_counts, references, rule,
                          unique, validate, cohen_kappa)
from quality_solutions import (asymmetric_noise_experiment, customer_checks, dawid_skene_binary,
                               kappa_from_table, prevalence_paradox)


# ---- validation ----

def test_make_tables_clean_has_no_faults():
    c, o, truth = make_tables(faulty=False)
    assert truth == {}
    assert validate(c, customer_checks())["failed_rows"].sum() == 0
    assert validate(o, [unique("order_id"), references("customer_id", c["customer_id"])])["failed_rows"].sum() == 0


def test_injected_faults_are_found_with_exact_counts():
    c, o, truth = make_tables()
    rep = validate(c, customer_checks()).set_index("check")["failed_rows"]
    assert rep["customer_id unique"] == truth["duplicate_rows"]
    assert rep["email not null"] == truth["missing_email"]
    assert rep["age in [18, 100]"] == truth["bad_age"]
    assert rep["country in allowed set"] == truth["bad_country"]
    rep_o = validate(o, [references("customer_id", c["customer_id"]),
                         rule("amount is positive", lambda d: d["amount"] > 0)]).set_index("check")["failed_rows"]
    assert rep_o["customer_id refers to an existing key"] == truth["orphan_orders"]
    assert rep_o["amount is positive"] == truth["negative_amount"]


def test_checks_match_plain_pandas_on_faulty_table():
    c, _, _ = make_tables()
    assert (~in_range("age", 18, 100).ok(c)).sum() == ((c["age"] < 18) | (c["age"] > 100)).sum()
    assert (~unique("customer_id").ok(c)).sum() == c["customer_id"].duplicated(keep=False).sum()


def test_tolerance_and_empty_table():
    df = pd.DataFrame({"x": [1.0, None, 3.0, 4.0]})
    strict, lax = not_null("x"), not_null("x", tolerance=0.3)
    rep = validate(df, [strict, lax])
    assert rep["passed"].tolist() == [False, True]
    assert rep["failed_rows"].tolist() == [1, 1]
    empty = validate(df.iloc[:0], [strict])
    assert empty["passed"].tolist() == [True]


def test_unique_ignores_nulls_and_failing_rows():
    df = pd.DataFrame({"k": ["a", "b", "a", None, None]})
    chk = unique("k")
    assert (~chk.ok(df)).sum() == 2
    assert failing_rows(df, chk)["k"].tolist() == ["a", "a"]


def test_matches_and_in_set_skip_missing():
    df = pd.DataFrame({"e": ["a@b.com", "bad", None], "c": ["DE", "XX", None]})
    assert (~matches("e", r"[^@\s]+@[^@\s]+\.[a-z]+").ok(df)).tolist() == [False, True, False]
    assert (~in_set("c", {"DE"}).ok(df)).tolist() == [False, True, False]


def test_infer_schema_catches_new_category_and_range_but_not_shift():
    ref, _, _ = make_tables(faulty=False, seed=0)
    schema = infer_schema(ref)
    assert validate(ref, schema)["passed"].all()
    new, _, _ = make_tables(faulty=False, seed=1)
    new.loc[:9, "country"] = "GB"
    new.loc[10:19, "age"] = 500.0
    failed = validate(new, schema).query("not passed")["check"].tolist()
    assert "country in allowed set" in failed and "age in [18.0, 89.0]" in failed
    shifted, _, _ = make_tables(faulty=False, seed=2)
    shifted["age"] = np.clip(shifted["age"] + 25, 18, 89)
    assert validate(shifted, schema)["passed"].all()


# ---- agreement ----

def test_cohen_kappa_matches_sklearn_random():
    rng = np.random.default_rng(0)
    for k in (2, 3, 5):
        for _ in range(10):
            a = rng.integers(0, k, 200)
            b = np.where(rng.random(200) < 0.6, a, rng.integers(0, k, 200))
            assert cohen_kappa(a, b) == pytest.approx(cohen_kappa_score(a, b))
            for w in ("linear", "quadratic"):
                assert cohen_kappa(a, b, w) == pytest.approx(cohen_kappa_score(a, b, weights=w))


def test_cohen_kappa_extremes():
    a = np.array([0, 1, 0, 1, 1, 0])
    assert cohen_kappa(a, a) == pytest.approx(1.0)
    assert cohen_kappa(a, 1 - a) == pytest.approx(-1.0)
    assert np.isnan(cohen_kappa([1, 1, 1], [1, 1, 1]))
    assert cohen_kappa(["x", "y", "x", "y"], ["x", "y", "y", "y"]) == pytest.approx(
        cohen_kappa_score(["x", "y", "x", "y"], ["x", "y", "y", "y"]))


def test_fleiss_kappa_matches_statsmodels_and_perfect_agreement():
    rng = np.random.default_rng(1)
    for n_raters in (3, 5, 8):
        truth = rng.integers(0, 4, 150)
        ratings = np.stack([np.where(rng.random(150) < 0.7, truth, rng.integers(0, 4, 150))
                            for _ in range(n_raters)], axis=1)
        counts = ratings_to_counts(ratings, 4)
        assert counts.sum(axis=1).tolist() == [n_raters] * 150
        assert fleiss_kappa(counts) == pytest.approx(sm_fleiss_kappa(counts))
    perfect = ratings_to_counts(np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]]), 3)
    assert fleiss_kappa(perfect) == pytest.approx(1.0)


def test_fleiss_with_two_raters_close_to_cohen():
    rng = np.random.default_rng(2)
    a = rng.integers(0, 3, 2000)
    b = np.where(rng.random(2000) < 0.7, a, rng.integers(0, 3, 2000))
    counts = ratings_to_counts(np.stack([a, b], axis=1), 3)
    assert fleiss_kappa(counts) == pytest.approx(cohen_kappa(a, b), abs=0.01)


def test_majority_vote_accuracy_and_ties():
    rng = np.random.default_rng(0)
    truth = rng.integers(0, 2, 5000)
    ratings = np.stack([np.where(rng.random(5000) < 0.8, truth, 1 - truth) for _ in range(5)], axis=1)
    acc = (majority_vote(ratings, 2) == truth).mean()
    assert acc == pytest.approx(0.94208, abs=0.01)           # closed form: 0.9421
    tie = np.array([[0, 1]])
    seen = {int(majority_vote(tie, 2, np.random.default_rng(s))[0]) for s in range(30)}
    assert seen == {0, 1}


# ---- label noise ----

def test_flip_labels_properties():
    y = np.random.default_rng(0).integers(0, 10, 20_000)
    noisy, flipped = flip_labels(y, 0.2, 10, np.random.default_rng(1))
    assert flipped.mean() == pytest.approx(0.2, abs=0.01)
    assert (noisy[flipped] != y[flipped]).all() and (noisy[~flipped] == y[~flipped]).all()
    assert set(noisy) <= set(range(10))
    same, none = flip_labels(y, 0.0, 10, np.random.default_rng(1))
    assert (same == y).all() and not none.any()


def test_confident_joint_on_clean_perfect_predictions():
    labels = np.array([0, 0, 1, 1, 2, 2])
    probs = np.eye(3)[labels] * 0.9 + 0.05
    C = confident_joint(probs, labels)
    assert (C == 2 * np.eye(3, dtype=int)).all()
    assert not find_label_issues(probs, labels).any()


def test_find_label_issues_flags_obvious_error():
    labels = np.array([0] * 10 + [1] * 10)
    probs = np.where(np.arange(20)[:, None] < 10, [0.9, 0.1], [0.1, 0.9])
    labels = labels.copy()
    labels[3] = 1                                     # model says class 0 with 0.9
    issues = find_label_issues(probs, labels)
    assert issues.sum() == 1 and issues[3]


def test_label_issue_detection_on_digits():
    X, y = load_digits(return_X_y=True)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0, stratify=y)
    mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=300))
    noisy, flipped = flip_labels(y_tr, 0.2, 10, np.random.default_rng(0))
    probs = cross_val_predict(mk(), X_tr, noisy, cv=StratifiedKFold(5, shuffle=True, random_state=0),
                              method="predict_proba")
    issues = find_label_issues(probs, noisy)
    precision = (issues & flipped).sum() / issues.sum()
    recall = (issues & flipped).sum() / flipped.sum()
    assert precision > 0.85 and recall > 0.6
    acc_noisy = mk().fit(X_tr, noisy).score(X_te, y_te)
    acc_clean = mk().fit(X_tr[~issues], noisy[~issues]).score(X_te, y_te)
    assert acc_clean > acc_noisy
    # out-of-sample matters: in-sample probabilities find much fewer errors
    in_sample = mk().fit(X_tr, noisy).predict_proba(X_tr)
    assert (find_label_issues(in_sample, noisy) & flipped).sum() < (issues & flipped).sum()


# ---- exercise solutions ----

def test_kappa_from_table():
    assert kappa_from_table([[40, 10], [5, 45]]) == pytest.approx(0.7)
    a = np.repeat([0, 0, 1, 1], [40, 10, 5, 45])
    b = np.repeat([0, 1, 0, 1], [40, 10, 5, 45])
    assert kappa_from_table([[40, 10], [5, 45]]) == pytest.approx(cohen_kappa_score(a, b))


def test_prevalence_paradox():
    balanced, rare = prevalence_paradox()
    for t in (balanced, rare):
        assert np.trace(t) / t.sum() == pytest.approx(0.9)
    assert kappa_from_table(balanced) == pytest.approx(0.8)
    assert kappa_from_table(rare) < 0


def test_asymmetric_noise_hurts_the_affected_class_more():
    r = asymmetric_noise_experiment()
    assert r["recall4_asymmetric"] < r["recall4_symmetric"] - 0.2
    assert r["accuracy_asymmetric"] > 0.85


def test_dawid_skene_recovers_error_rates_and_beats_majority():
    rng = np.random.default_rng(0)
    N = 1500
    y = (rng.random(N) < 0.3).astype(int)
    ann = [(0.9, 0.9), (0.85, 0.8), (0.7, 0.9), (0.6, 0.6), (0.95, 0.7)]
    R = np.stack([np.where(y == 1, rng.random(N) < se, rng.random(N) < 1 - sp).astype(int) for se, sp in ann], axis=1)
    q, sens, spec, prior = dawid_skene_binary(R)
    mv = (R.mean(axis=1) > 0.5).astype(int)
    assert ((q > 0.5) == y).mean() >= (mv == y).mean()
    assert prior == pytest.approx(0.3, abs=0.05)
    assert np.allclose(sens, [a[0] for a in ann], atol=0.07)
    assert np.allclose(spec, [a[1] for a in ann], atol=0.07)
    assert ((0 <= q) & (q <= 1)).all()
