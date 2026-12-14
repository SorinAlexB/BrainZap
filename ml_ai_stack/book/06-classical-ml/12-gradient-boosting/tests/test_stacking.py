import numpy as np
from sklearn.ensemble import RandomForestClassifier, StackingClassifier, VotingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import log_loss

from stacking_scratch import StackScratch, make_nonlinear_mix, out_of_fold_proba


def _setup():
    X, y = make_nonlinear_mix(1200, seed=1)
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=0.4, random_state=0)
    models = [make_pipeline(StandardScaler(), LogisticRegression()),
              make_pipeline(StandardScaler(), KNeighborsClassifier(15)),
              RandomForestClassifier(40, min_samples_leaf=3, random_state=0)]
    folds = list(StratifiedKFold(5, shuffle=True, random_state=0).split(X_tr, y_tr))
    return X_tr, X_te, y_tr, y_te, models, folds


def test_out_of_fold_rows_are_never_predicted_by_a_model_that_saw_them():
    X_tr, _, y_tr, _, models, folds = _setup()
    Z = out_of_fold_proba(models[:1], X_tr, y_tr, folds)
    assert Z.shape == (len(X_tr), 1)
    # recompute one fold by hand
    train, test = folds[2]
    hand = models[0].fit(X_tr[train], y_tr[train]).predict_proba(X_tr[test])[:, 1]
    assert np.allclose(Z[test, 0], hand)
    # in-fold predictions are more confident than out-of-fold ones
    in_fold = models[2].fit(X_tr, y_tr).predict_proba(X_tr)[:, 1]
    oof = out_of_fold_proba(models[2:], X_tr, y_tr, folds)[:, 0]
    assert log_loss(y_tr, in_fold) < log_loss(y_tr, oof)


def test_scratch_stack_equals_stacking_classifier_with_same_folds():
    X_tr, X_te, y_tr, _, models, folds = _setup()
    mine = StackScratch(models, folds=folds).fit(X_tr, y_tr)
    sk = StackingClassifier([(f"m{i}", m) for i, m in enumerate(models)], final_estimator=LogisticRegression(), cv=folds).fit(X_tr, y_tr)
    assert np.allclose(sk.transform(X_te), mine.transform(X_te))
    assert np.allclose(sk.final_estimator_.coef_, mine.blender_.coef_, atol=1e-6)
    assert np.allclose(sk.predict_proba(X_te), mine.predict_proba(X_te), atol=1e-6)
    assert (sk.predict(X_te) == mine.predict(X_te)).all()


def test_stack_beats_equal_weight_vote_on_mixed_signal_data():
    X_tr, X_te, y_tr, y_te, models, folds = _setup()
    stack = StackScratch(models, folds=folds).fit(X_tr, y_tr)
    vote = VotingClassifier([(f"m{i}", m) for i, m in enumerate(models)], voting="soft").fit(X_tr, y_tr)
    assert log_loss(y_te, stack.predict_proba(X_te)[:, 1]) < log_loss(y_te, vote.predict_proba(X_te)[:, 1])


def test_data_generator_is_binary_and_reproducible():
    X, y = make_nonlinear_mix(500, seed=3)
    X2, y2 = make_nonlinear_mix(500, seed=3)
    assert X.shape == (500, 8) and set(np.unique(y)) <= {0, 1}
    assert np.array_equal(X, X2) and np.array_equal(y, y2)
    assert 0.3 < y.mean() < 0.7
