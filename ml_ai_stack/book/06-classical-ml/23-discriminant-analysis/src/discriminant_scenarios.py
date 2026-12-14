"""Four log-odds, checked numerically, and a six-scenario comparison of classifiers (chapter 6.23, Steps 5-6)."""
from __future__ import annotations

import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier


# ---------- Gaussian naive Bayes log-odds, written out ----------

def fit_gaussian_nb(X, y, shared_variance: bool = False) -> dict:
    """Two-class Gaussian naive Bayes. With shared_variance=True every feature has one pooled variance for both classes
    (so NB becomes LDA with a diagonal covariance); otherwise each class has its own variance per feature."""
    X, y = np.asarray(X, dtype=float), np.asarray(y)
    X0, X1 = X[y == 0], X[y == 1]
    mu = np.array([X0.mean(0), X1.mean(0)])
    var = np.array([X0.var(0), X1.var(0)])
    if shared_variance:
        pooled = (((X0 - mu[0]) ** 2).sum(0) + ((X1 - mu[1]) ** 2).sum(0)) / len(X)
        var = np.array([pooled, pooled])
    return dict(mu=mu, var=var, log_prior_ratio=np.log(len(X1) / len(X0)))


def nb_feature_term(model: dict, j: int, x: np.ndarray) -> np.ndarray:
    """g_j(x) = log p(x | class 1, feature j) - log p(x | class 0, feature j): the feature's part of the log-odds."""
    mu, var = model["mu"][:, j], model["var"][:, j]
    log_p = [-0.5 * (np.log(2 * np.pi * var[c]) + (x - mu[c]) ** 2 / var[c]) for c in (0, 1)]
    return log_p[1] - log_p[0]


def nb_log_odds(model: dict, X: np.ndarray) -> np.ndarray:
    """log P(y=1 | x) / P(y=0 | x) = log prior ratio + sum_j g_j(x_j)."""
    X = np.asarray(X, dtype=float)
    return model["log_prior_ratio"] + sum(nb_feature_term(model, j, X[:, j]) for j in range(X.shape[1]))


def second_difference_along_line(f, point, direction, h: float = 0.5) -> float:
    """f(p + h d) - 2 f(p) + f(p - h d) for a function of an (m, p) array; 0 for every p, d exactly when f is linear."""
    p, d = np.asarray(point, dtype=float), np.asarray(direction, dtype=float)
    vals = f(np.array([p - h * d, p, p + h * d]))
    return float(vals[0] - 2 * vals[1] + vals[2])


def mixed_difference(f, point, h: float = 0.5) -> float:
    """f(x+h, y+h) - f(x+h, y) - f(x, y+h) + f(x, y) for a function of 2-D points; 0 when f(x, y) = g(x) + k(y)."""
    p = np.asarray(point, dtype=float)
    pts = np.array([p + [h, h], p + [h, 0], p + [0, h], p])
    v = f(pts)
    return float(v[0] - v[1] - v[2] + v[3])


# ---------- six scenarios ----------

def _two_class_gaussian(n_per_class, rng, mean1, cov0, cov1):
    X0 = rng.multivariate_normal([0, 0], cov0, n_per_class)
    X1 = rng.multivariate_normal(mean1, cov1, n_per_class)
    return np.vstack([X0, X1]), np.r_[np.zeros(n_per_class, int), np.ones(n_per_class, int)]


def _t_features(n_per_class, rng, mean1, df=3):
    X0 = rng.standard_t(df, (n_per_class, 2))
    X1 = rng.standard_t(df, (n_per_class, 2)) + mean1
    return np.vstack([X0, X1]), np.r_[np.zeros(n_per_class, int), np.ones(n_per_class, int)]


def _logistic_truth(n_per_class, rng, logit):
    """Draw X ~ N(0, I), label by P(y=1|x) = sigmoid(logit(x)); keep drawing until each class has n_per_class rows."""
    rows = {0: [], 1: []}
    while min(len(rows[0]), len(rows[1])) < n_per_class:
        X = rng.normal(size=(2000, 2))
        y = (rng.random(2000) < 1 / (1 + np.exp(-logit(X)))).astype(int)
        for c in (0, 1):
            rows[c].extend(X[y == c])
    X = np.vstack([np.array(rows[0][:n_per_class]), np.array(rows[1][:n_per_class])])
    return X, np.r_[np.zeros(n_per_class, int), np.ones(n_per_class, int)]


SCENARIOS = {
    1: "independent normals, different means",
    2: "correlated normals (rho = -0.5, shared), different means",
    3: "t(3) features, different means",
    4: "normals with different covariances (rho = +0.5 and -0.5)",
    5: "logistic truth quadratic in x1, x2 and x1*x2",
    6: "highly nonlinear (sine-product) truth",
}


def draw_scenario(k: int, n_per_class: int, rng: np.random.Generator):
    """Training or test data for scenario k (1..6) with n_per_class rows in each class."""
    I = np.eye(2)
    if k == 1:
        return _two_class_gaussian(n_per_class, rng, [1.0, 0.7], I, I)
    if k == 2:
        C = np.array([[1.0, -0.5], [-0.5, 1.0]])
        return _two_class_gaussian(n_per_class, rng, [1.0, 0.7], C, C)
    if k == 3:
        return _t_features(n_per_class, rng, np.array([1.0, 0.7]))
    if k == 4:
        return _two_class_gaussian(n_per_class, rng, [0.5, 0.0], np.array([[1.0, 0.5], [0.5, 1.0]]),
                                   np.array([[1.0, -0.5], [-0.5, 1.0]]))
    if k == 5:
        return _logistic_truth(n_per_class, rng, lambda X: -0.5 + 1.2 * X[:, 0] ** 2 - 1.2 * X[:, 1] ** 2 + 1.5 * X[:, 0] * X[:, 1])
    if k == 6:
        return _logistic_truth(n_per_class, rng, lambda X: 5.0 * np.sin(1.5 * X[:, 0]) * np.sin(1.5 * X[:, 1]))
    raise ValueError("scenario must be 1..6")


METHODS = ("logistic", "LDA", "QDA", "NB", "kNN-1", "kNN-CV")


def make_method(name: str):
    if name == "logistic":
        return LogisticRegression(C=1e6, max_iter=1000)
    if name == "LDA":
        return LinearDiscriminantAnalysis()
    if name == "QDA":
        return QuadraticDiscriminantAnalysis()
    if name == "NB":
        return GaussianNB()
    if name == "kNN-1":
        return KNeighborsClassifier(1)
    if name == "kNN-CV":
        return GridSearchCV(KNeighborsClassifier(), {"n_neighbors": [1, 3, 5, 9, 15, 25]}, cv=5)
    raise ValueError(name)


def run_scenarios(n_per_class: int = 50, n_reps: int = 20, n_test_per_class: int = 1000, scenarios=range(1, 7),
                  seed: int = 0) -> dict:
    """Test error of each method in each scenario, over n_reps training sets (one fixed test set per replicate).

    Returns {scenario: {method: array of n_reps test error rates}}.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for k in scenarios:
        out[k] = {m: [] for m in METHODS}
        for _ in range(n_reps):
            X, y = draw_scenario(k, n_per_class, rng)
            Xt, yt = draw_scenario(k, n_test_per_class, rng)
            for m in METHODS:
                out[k][m].append(np.mean(make_method(m).fit(X, y).predict(Xt) != yt))
        out[k] = {m: np.array(v) for m, v in out[k].items()}
    return out
