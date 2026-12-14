import math

import numpy as np
import pytest
from scipy.stats import norm
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.linear_model import LinearRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import PolynomialFeatures

from learning_setup import (MajorityClassifier, MeanRegressor, PolynomialRegressor,
                            bayes_error_two_gaussians, make_sine_data, make_two_gaussians, mse,
                            standard_error, train_test_split_scratch, zero_one_loss)
from learning_setup_solutions import (average_train_mse_linear_truth, bayes_error_by_gap,
                                      optimism, risk_of_true_function, stratified_split,
                                      n_test_for_margin)


def test_split_is_a_partition_and_keeps_rows_aligned():
    x = np.arange(101)
    y = x * 10
    x_tr, x_te, y_tr, y_te = train_test_split_scratch(x, y, test_size=0.2, seed=3)
    assert len(x_te) == math.ceil(0.2 * 101) == 21
    assert sorted(np.concatenate([x_tr, x_te]).tolist()) == list(range(101))
    assert np.array_equal(y_tr, x_tr * 10) and np.array_equal(y_te, x_te * 10)


def test_split_rejects_bad_input():
    with pytest.raises(ValueError):
        train_test_split_scratch(np.arange(3), np.arange(4))
    with pytest.raises(ValueError):
        train_test_split_scratch(np.arange(3), test_size=1.5)


def test_losses():
    assert mse([1, 2, 3], [1, 2, 5]) == pytest.approx(4 / 3)
    assert zero_one_loss([0, 1, 1, 0], [0, 0, 1, 1]) == 0.5


def test_baselines_match_sklearn_dummies():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(50, 2))
    y = rng.normal(size=50)
    assert MeanRegressor().fit(X, y).predict(X[:3]) == pytest.approx(DummyRegressor().fit(X, y).predict(X[:3]))
    labels = np.array([2, 0, 2, 1, 0, 2, 0])          # tie between 0 and 2 at three each
    assert MajorityClassifier().fit(labels, labels).label_ == DummyClassifier().fit(
        labels.reshape(-1, 1), labels).predict([[0]])[0] == 0


@pytest.mark.parametrize("degree", [0, 1, 2, 3, 5])
def test_polynomial_matches_sklearn(degree):
    x, y = make_sine_data(60, seed=4)
    ours = PolynomialRegressor(degree).fit(x, y).predict(x)
    sk = make_pipeline(PolynomialFeatures(degree), LinearRegression()).fit(x.reshape(-1, 1), y)
    assert ours == pytest.approx(sk.predict(x.reshape(-1, 1)), abs=1e-8)


def test_training_error_never_increases_with_degree():
    x, y = make_sine_data(30, seed=2)
    errs = [mse(y, PolynomialRegressor(d).fit(x, y).predict(x)) for d in range(8)]
    assert all(b <= a + 1e-12 for a, b in zip(errs, errs[1:]))


def test_standard_error_formula():
    l = np.array([1.0, 2.0, 3.0, 4.0])
    assert standard_error(l) == pytest.approx(np.std(l, ddof=1) / 2)
    with pytest.raises(ValueError):
        standard_error([1.0])


def test_bayes_error_matches_scipy_and_simulation():
    assert bayes_error_two_gaussians(0, 2, 1) == pytest.approx(norm.cdf(-1))
    assert bayes_error_two_gaussians(3, 0, 2) == pytest.approx(norm.cdf(-0.75))
    x, y = make_two_gaussians(200_000, seed=1)
    assert zero_one_loss(y, (x > 1).astype(int)) == pytest.approx(norm.cdf(-1), abs=0.005)


def test_ex1_noise_floor():
    assert risk_of_true_function(0.5) == pytest.approx(0.25, rel=0.01)


def test_ex2_bayes_error_by_gap():
    errs = bayes_error_by_gap([0.0, 1.0, 2.0, 4.0])
    assert errs[0] == pytest.approx(0.5)
    assert all(b < a for a, b in zip(errs, errs[1:]))


def test_ex3_stratified_split():
    y = np.array([0] * 950 + [1] * 50)
    tr, te = stratified_split(y, test_size=0.2, seed=0)
    assert len(np.intersect1d(tr, te)) == 0 and len(tr) + len(te) == 1000
    assert (y[te] == 1).sum() == 10 and (y[te] == 0).sum() == 190


def test_ex4_margin():
    m = n_test_for_margin(0.9, 0.01)
    assert m == 3458
    assert 1.96 * math.sqrt(0.9 * 0.1 / m) <= 0.01 < 1.96 * math.sqrt(0.9 * 0.1 / (m - 1))


@pytest.mark.parametrize("degree", [1, 3])
def test_ex5_train_mse_formula(degree):
    n, p = 20, degree + 1
    got = average_train_mse_linear_truth(n, degree, sims=3000, seed=1)
    assert got == pytest.approx((n - p) / n, rel=0.04)


def test_ex5_optimism_grows():
    o3, o5, o8 = optimism(3, sims=150), optimism(5, sims=150), optimism(8, sims=150)
    assert 0 < o3 < o5 < o8


# ---------- online learning and association rules ----------

def test_online_stream_matches_batch_fit():
    from sklearn.linear_model import LinearRegression, SGDRegressor
    from online_assoc import make_stream
    chunks = list(make_stream(n_chunks=20, chunk=200, seed=0))
    X = np.vstack([c[0] for c in chunks])
    y = np.concatenate([c[1] for c in chunks])
    batch = LinearRegression().fit(X, y)
    online = SGDRegressor(learning_rate="constant", eta0=0.01, penalty=None, random_state=0)
    for Xc, yc in chunks:
        online.partial_fit(Xc, yc)
    assert np.all(np.abs(online.coef_ - batch.coef_) <= 0.05 * np.abs(batch.coef_))


def test_larger_learning_rate_recovers_faster_after_drift():
    from sklearn.linear_model import SGDRegressor
    from online_assoc import make_stream

    def mse_after_flip(eta):
        m = SGDRegressor(learning_rate="constant", eta0=eta, penalty=None, random_state=0)
        out = []
        for t, (X, y) in enumerate(make_stream(20, 200, flip_at=10, seed=0)):
            if t == 12:
                out.append(float(np.mean((m.predict(X) - y) ** 2)))
            m.partial_fit(X, y)
        return out[0]

    assert mse_after_flip(0.05) < 1.0 < mse_after_flip(0.001)


def test_rule_metrics_match_pandas():
    import pandas as pd
    from online_assoc import rule_metrics
    rng = np.random.default_rng(0)
    items = list("abcde")
    rows = rng.random((200, 5)) < [0.5, 0.4, 0.3, 0.2, 0.6]
    rows[:, 1] |= rows[:, 0] & (rng.random(200) < 0.5)           # make a -> b informative
    baskets = [frozenset(i for i, f in zip(items, r) if f) for r in rows]
    df = pd.DataFrame(rows, columns=items)
    m = rule_metrics(baskets, frozenset("a"), frozenset("b"))
    both = (df.a & df.b).mean()
    assert np.isclose(m["support"], both)
    assert np.isclose(m["confidence"], both / df.a.mean())
    assert np.isclose(m["lift"], both / df.a.mean() / df.b.mean())


def test_apriori_equals_brute_force_and_prunes():
    from itertools import combinations
    from online_assoc import apriori, support
    rng = np.random.default_rng(1)
    items = list("abcdef")
    baskets = [frozenset(i for i in items if rng.random() < p) for p in rng.choice([0.2, 0.5, 0.7], 80)
               for _ in [0]]
    baskets = [b for b in baskets if b] or [frozenset("a")]
    freq, counted = apriori(baskets, 0.25)
    brute = {frozenset(c): support(baskets, frozenset(c)) for k in range(1, 7)
             for c in combinations(items, k) if support(baskets, frozenset(c)) >= 0.25}
    assert freq.keys() == brute.keys()
    assert counted <= 2 ** len(items) - 1
