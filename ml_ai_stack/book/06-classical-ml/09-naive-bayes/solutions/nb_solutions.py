"""Reference solutions for the chapter 6.9 exercises.

Exercise 1 (by hand). Training data is the six-message spam example of the
chapter: spam has 10 tokens (win 2, money 2, now 2, a 1, free 2, prize 1), ham
has 10 tokens, vocabulary V = 12, priors 1/2 each. For "win free prize" with
alpha = 1: spam word probabilities (2+1)/22, (2+1)/22, (1+1)/22; ham gives
(0+1)/22 for each of the three words. The score ratio is
(3*3*2)/(1*1*1) = 18, so P(spam) = 18/19 = 0.947. With alpha = 0.5 the
denominators are 10 + 0.5*12 = 16 and the ratio becomes
(2.5*2.5*1.5)/(0.5*0.5*0.5) = 75, P(spam) = 75/76 = 0.987: less smoothing, more
extreme probabilities.

Exercise 2 (parameters). Gaussian: a mean and a variance per class and feature,
2*K*d, plus K-1 free prior numbers. Multinomial: V-1 free numbers per class
(they sum to 1). Bernoulli: d per class. A full joint over d binary features
needs 2**d - 1 per class, which is why the naive assumption is needed at all.

Exercise 3 (linear form). With two classes the log posterior odds of
multinomial NB are (w1 - w0) . x + (b1 - b0), so P(y=1|x) = sigmoid of that:
the same functional form as logistic regression, with weights set by counting.

Exercise 4 (choosing alpha). Cross-validate alpha on the training data only.

Exercise 5 (boundary). One feature, two classes, equal variance sigma^2. The
two log scores are equal when
    log pi1 - (x - mu1)^2 / (2 sigma^2) = log pi0 - (x - mu0)^2 / (2 sigma^2),
which is linear in x:  x* = (mu0 + mu1)/2 + sigma^2 log(pi0/pi1) / (mu1 - mu0).
With equal priors the boundary is the midpoint; a rarer class 1 pushes it toward
mu1 (the model needs stronger evidence to predict the rare class).
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import brentq
from sklearn.model_selection import StratifiedKFold

from naive_bayes_scratch import GaussianNB, MultinomialNB, count_matrix

SPAM_DOCS = ["win money now", "win a free prize now", "free money",
             "meeting at noon", "lunch at noon now", "project meeting notes"]
SPAM_LABELS = np.array(["spam", "spam", "spam", "ham", "ham", "ham"])


def spam_posterior(message: str, alpha: float) -> float:
    """Exercise 1: P(spam | message) for the chapter's six-message training set."""
    X, vocab = count_matrix(SPAM_DOCS)
    model = MultinomialNB(alpha).fit(X, SPAM_LABELS)
    q, _ = count_matrix([message], vocab)
    return float(model.predict_proba(q)[0, list(model.classes_).index("spam")])


def parameter_count(kind: str, n_classes: int, n_features: int) -> int:
    """Exercise 2: number of free parameters of a naive Bayes model (priors included).

    kind is "gaussian", "multinomial" (n_features = vocabulary size), "bernoulli",
    or "full_binary_joint" (no independence assumption, d binary features).
    """
    priors = n_classes - 1
    if kind == "gaussian":
        return priors + 2 * n_classes * n_features
    if kind == "multinomial":
        return priors + n_classes * (n_features - 1)
    if kind == "bernoulli":
        return priors + n_classes * n_features
    if kind == "full_binary_joint":
        return priors + n_classes * (2 ** n_features - 1)
    raise ValueError(kind)


def binary_log_odds_weights(model: MultinomialNB) -> tuple[np.ndarray, float]:
    """Exercise 3: (w, b) with log P(y=1|x)/P(y=0|x) = x @ w + b for two-class multinomial NB."""
    W, b = model.linear_form()
    if W.shape[0] != 2:
        raise ValueError("needs exactly two classes")
    return W[1] - W[0], float(b[1] - b[0])


def best_alpha(X: np.ndarray, y: np.ndarray, alphas: list[float], n_splits: int = 5,
               seed: int = 0) -> tuple[float, dict[float, float]]:
    """Exercise 4: the alpha with the highest mean stratified k-fold accuracy.

    Ties go to the first (smallest listed) alpha. Returns (best alpha, {alpha: mean accuracy}).
    """
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    scores = {}
    for a in alphas:
        accs = [MultinomialNB(a).fit(X[tr], y[tr]).score(X[va], y[va]) for tr, va in skf.split(X, y)]
        scores[a] = float(np.mean(accs))
    best = max(alphas, key=lambda a: scores[a])
    return best, scores


def gaussian_boundary_1d(mu0: float, mu1: float, sigma: float, pi0: float) -> float:
    """Exercise 5: the x where two equal-variance Gaussian classes have equal posterior."""
    return (mu0 + mu1) / 2 + sigma ** 2 * np.log(pi0 / (1 - pi0)) / (mu1 - mu0)


def fitted_boundary_1d(mu0: float, mu1: float, sigma: float, pi0: float, n: int = 200_000,
                       seed: int = 0) -> float:
    """Exercise 5: fit our GaussianNB to simulated data and find where P(y=1|x) = 0.5."""
    rng = np.random.default_rng(seed)
    y = (rng.random(n) >= pi0).astype(int)
    x = rng.normal(np.where(y == 0, mu0, mu1), sigma)[:, None]
    model = GaussianNB().fit(x, y)
    f = lambda t: model.predict_proba(np.array([[t]]))[0, 1] - 0.5
    return float(brentq(f, mu0 - 3 * sigma, mu1 + 3 * sigma))
