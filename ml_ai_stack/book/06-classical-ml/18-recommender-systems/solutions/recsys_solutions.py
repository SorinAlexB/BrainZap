"""Reference solutions for the chapter 6.18 exercises.

Exercise 1 (by hand). Recommended list [3, 7, 1, 9, 4]; the user's test ratings are
{7: 5, 9: 4, 2: 5}, all >= 4, so the relevant set is {7, 9, 2}.
  precision@3 = |{3, 7, 1} & {7, 9, 2}| / 3 = 1/3
  recall@3    = 1 / 3 (one of the three relevant items is in the top 3)
  DCG@3  = 0/log2(2) + 5/log2(3) + 0/log2(4) = 3.1546
  IDCG@3 = 5/log2(2) + 5/log2(3) + 4/log2(4) = 5 + 3.1546 + 2 = 10.1546
  NDCG@3 = 3.1546 / 10.1546 = 0.3107
At k = 5 item 9 enters at position 4: DCG@5 = 3.1546 + 4/log2(5) = 4.8774, and
IDCG@5 = IDCG@3 because only three items have nonzero gain, so NDCG@5 = 0.4803.

Exercise 3 (written part). On the chapter's data (train_full) popularity's top-10 lists
cover 9% of the 300 items and PureSVD's (5 factors) cover 37%. Popularity recommends
nearly the same ten items to everyone (they differ only where a user has already rated
one of them): good precision on a test set that is
itself popularity-biased, but no discovery and a feedback loop in which popular items get
more exposure and so more ratings. Personalized models spread recommendations over far
more of the catalogue.

Exercise 5 (popularity penalty). On the Step 7 data, a penalty on log popularity
moves recommendations into the long tail. lambda 0, 0.1, 0.25, 0.5, 1 gives NDCG@10
0.149, 0.147, 0.140, 0.118, 0.067 and coverage 65%, 71%, 77%, 89%, 94%: about 6% of NDCG
buys 77% coverage, 21% buys 89%, and beyond that accuracy collapses. The offline loss overstates the online cost, because
the test clicks were collected under a system that showed popular items, so the logs
reward popular items (the feedback loop of Step 8).
"""
from __future__ import annotations

import numpy as np


def hand_metrics() -> dict[str, float]:
    """The numbers of Exercise 1, computed directly from the definitions."""
    log2 = np.log2
    dcg3 = 5 / log2(3)
    idcg3 = 5 / log2(2) + 5 / log2(3) + 4 / log2(4)
    dcg5 = dcg3 + 4 / log2(5)
    return {"precision@3": 1 / 3, "recall@3": 1 / 3,
            "ndcg@3": dcg3 / idcg3, "ndcg@5": dcg5 / idcg3}


def fold_in_user(Q: np.ndarray, mu: float, items: np.ndarray, ratings: np.ndarray,
                 reg: float) -> np.ndarray:
    """Factor vector for a new user from a few ratings, keeping the item factors Q fixed.

    It is one ALS half-step for a single user: p = (Q_I^T Q_I + reg I)^-1 Q_I^T (r - mu).
    This is how an ALS model serves a user who signed up after training, without refitting.
    """
    QI = Q[np.asarray(items)]
    k = Q.shape[1]
    return np.linalg.solve(QI.T @ QI + reg * np.eye(k), QI.T @ (np.asarray(ratings, float) - mu))


def catalog_coverage(rec_lists: list[np.ndarray], n_items: int) -> float:
    """Fraction of the catalogue that appears in at least one user's recommendation list."""
    if not rec_lists:
        return 0.0
    return len(set(np.concatenate(rec_lists).tolist())) / n_items


class ImplicitALS:
    """Weighted matrix factorization for implicit feedback (Hu, Koren, Volinsky 2008).

    Preference p_ui = 1 if the user interacted with item i, else 0, for EVERY cell.
    Confidence c_ui = 1 + alpha * r_ui (r_ui = 0 for missing cells). Minimize
        sum_{u,i} c_ui (p_ui - x_u . y_i)^2 + reg (|X|^2 + |Y|^2)
    by alternating exact solves  x_u = (Y^T C_u Y + reg I)^-1 Y^T C_u p_u.
    Dense matrices: fine for a few hundred users and items, not for millions.
    """

    def __init__(self, n_factors: int = 5, reg: float = 10.0, alpha: float = 1.0,
                 n_iters: int = 10, seed: int = 0):
        self.n_factors, self.reg, self.alpha = n_factors, reg, alpha
        self.n_iters, self.seed = n_iters, seed

    @staticmethod
    def _solve(C: np.ndarray, Pref: np.ndarray, Y: np.ndarray, reg: float) -> np.ndarray:
        k = Y.shape[1]
        out = np.empty((C.shape[0], k))
        for a in range(C.shape[0]):
            YC = Y.T * C[a]                       # Y^T C_a, shape (k, n_other)
            out[a] = np.linalg.solve(YC @ Y + reg * np.eye(k), YC @ Pref[a])
        return out

    def objective(self) -> float:
        E = self.Pref_ - self.X_ @ self.Y_.T
        return float((self.C_ * E ** 2).sum() + self.reg * ((self.X_ ** 2).sum() + (self.Y_ ** 2).sum()))

    def fit(self, data) -> "ImplicitALS":
        rng = np.random.default_rng(self.seed)
        R = np.zeros((data.n_users, data.n_items))
        R[data.users, data.items] = data.ratings
        self.Pref_ = (R > 0).astype(float)
        self.C_ = 1.0 + self.alpha * R
        self.X_ = rng.normal(0, 0.1, (data.n_users, self.n_factors))
        self.Y_ = rng.normal(0, 0.1, (data.n_items, self.n_factors))
        self.objective_ = [self.objective()]
        for _ in range(self.n_iters):
            self.X_ = self._solve(self.C_, self.Pref_, self.Y_, self.reg)
            self.Y_ = self._solve(self.C_.T, self.Pref_.T, self.X_, self.reg)
            self.objective_.append(self.objective())
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.einsum("nk,nk->n", self.X_[users], self.Y_[items])


def recommend_for_new_user(als_model, items, ratings, k: int = 10) -> np.ndarray:
    """Top-k items for a user who is not in the training data, from a fitted `ALS` model."""
    p = fold_in_user(als_model.Q_, als_model.mu_, items, ratings, als_model.reg)
    scores = als_model.mu_ + als_model.Q_ @ p
    scores[np.asarray(items)] = -np.inf
    return np.argsort(-scores, kind="stable")[:k]



def popularity_penalty_tradeoff(model, train, test, users, lambdas, n_candidates: int = 100) -> list[tuple[float, float, float]]:
    """(lambda, NDCG@10, coverage) after reranking the model's top candidates by score - lambda log(1 + clicks)."""
    from recsys_pipeline import ranking_report, retrieve

    seen = train.seen()
    log_clicks = np.log1p(np.bincount(train.items, minlength=train.n_items))
    out = []
    for lam in lambdas:
        lists = {}
        for u in users:
            cand, sc = retrieve(model, u, seen[u], n_candidates)
            adjusted = sc - lam * log_clicks[cand]
            lists[u] = cand[np.argsort(-adjusted, kind="stable")[:10]]
        rep = ranking_report(lists, test, train)
        out.append((float(lam), rep["ndcg"], rep["coverage"]))
    return out
