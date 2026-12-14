import numpy as np
from scipy.stats import gaussian_kde

from kde_naive_bayes import KDENaiveBayes, bimodal_problem, log_kde, silverman_bandwidth
from naive_bayes_scratch import GaussianNB


def test_log_kde_matches_scipy_gaussian_kde():
    rng = np.random.default_rng(0)
    data = rng.normal(size=80)
    h = silverman_bandwidth(data)
    xs = np.linspace(-3, 3, 25)
    ref = gaussian_kde(data, bw_method=h / data.std(ddof=1))(xs)
    assert np.allclose(np.exp(log_kde(xs, data, h)), ref, rtol=1e-10)


def test_log_kde_is_stable_far_from_the_data():
    out = log_kde(np.array([1e3]), np.zeros(5), 0.5)
    assert np.isfinite(out).all() and out[0] < -1e5


def test_probabilities_sum_to_one_and_predict_is_argmax():
    X, y = bimodal_problem(200, 0)
    m = KDENaiveBayes().fit(X, y)
    P = m.predict_proba(X)
    assert np.allclose(P.sum(1), 1)
    assert np.array_equal(m.predict(X), m.classes_[P.argmax(1)])


def test_kde_nb_beats_gaussian_nb_by_more_than_five_points_on_bimodal_feature():
    gnb, knb = [], []
    for s in range(6):
        X, y = bimodal_problem(300, s)
        Xt, yt = bimodal_problem(3000, 100 + s)
        gnb.append((GaussianNB().fit(X, y).predict(Xt) == yt).mean())
        knb.append((KDENaiveBayes().fit(X, y).predict(Xt) == yt).mean())
    assert np.mean(knb) - np.mean(gnb) > 0.05


def test_the_two_tie_on_gaussian_data():
    gnb, knb = [], []
    for s in range(6):
        X, y = bimodal_problem(300, s, bimodal=False)
        Xt, yt = bimodal_problem(3000, 100 + s, bimodal=False)
        gnb.append((GaussianNB().fit(X, y).predict(Xt) == yt).mean())
        knb.append((KDENaiveBayes().fit(X, y).predict(Xt) == yt).mean())
    assert abs(np.mean(knb) - np.mean(gnb)) < 0.02
