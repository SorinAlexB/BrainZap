"""Recommender systems from scratch: baselines, item-based kNN, matrix factorization
(SGD and ALS), and ranking metrics (precision@k, recall@k, NDCG@k).

Ratings are stored as three parallel arrays: `users`, `items` (integer ids from 0)
and `ratings` (floats). That is the "long" or "triplet" format used by real
recommender data, and it never materializes the mostly empty user-item matrix
unless a method needs it.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------------------------------------------------------- data

@dataclass
class Ratings:
    users: np.ndarray    # int, shape (n,)
    items: np.ndarray    # int, shape (n,)
    ratings: np.ndarray  # float, shape (n,)
    n_users: int
    n_items: int
    true_scores: np.ndarray | None = None  # noise-free model score (synthetic data only)

    def __len__(self) -> int:
        return len(self.ratings)

    def subset(self, mask: np.ndarray) -> "Ratings":
        truth = None if self.true_scores is None else self.true_scores[mask]
        return Ratings(self.users[mask], self.items[mask], self.ratings[mask],
                       self.n_users, self.n_items, truth)


def make_synthetic_ratings(n_users: int = 500, n_items: int = 300, rank: int = 4,
                           ratings_per_user: tuple[int, int] = (10, 60),
                           noise: float = 0.5, selectivity: float = 1.0,
                           seed: int = 0) -> Ratings:
    """Star ratings 1..5 generated from a low-rank model plus noise.

    true score = 3.6 + user bias + item bias + p_u . q_i + noise, rounded and clipped to 1..5.
    Which items a user rates is not random: the chance of picking item i is proportional to
    popularity_i * exp(selectivity * p_u . q_i), where popularity_i = 1 / (popularity rank)^0.8.
    So the data has the long tail of real catalogues, and users mostly rate what they like.
    """
    rng = np.random.default_rng(seed)
    b_user = rng.normal(0, 0.4, n_users)
    b_item = rng.normal(0, 0.5, n_items)
    P = rng.normal(0, 1, (n_users, rank)) / np.sqrt(rank)
    Q = rng.normal(0, 1, (n_items, rank))
    popularity = 1.0 / np.arange(1, n_items + 1) ** 0.8
    popularity = popularity[rng.permutation(n_items)]
    popularity /= popularity.sum()
    us, its, rs, ts = [], [], [], []
    for u in range(n_users):
        m = min(int(rng.integers(ratings_per_user[0], ratings_per_user[1] + 1)), n_items)
        # Users mostly pick items they expect to like: selection depends on taste too.
        w = popularity * np.exp(selectivity * (Q @ P[u]))
        chosen = rng.choice(n_items, size=m, replace=False, p=w / w.sum())
        truth = 3.6 + b_user[u] + b_item[chosen] + Q[chosen] @ P[u]
        score = truth + rng.normal(0, noise, m)
        us.append(np.full(m, u))
        its.append(chosen)
        rs.append(np.clip(np.rint(score), 1, 5))
        ts.append(truth)
    return Ratings(np.concatenate(us), np.concatenate(its), np.concatenate(rs).astype(float),
                   n_users, n_items, np.concatenate(ts))


def split_ratings(data: Ratings, test_frac: float = 0.2, seed: int = 0) -> tuple[Ratings, Ratings]:
    """Random holdout of individual ratings (every user keeps at least one training rating)."""
    rng = np.random.default_rng(seed)
    test = rng.random(len(data)) < test_frac
    # Make sure each user has at least one rating left in training.
    for u in np.unique(data.users):
        idx = np.flatnonzero(data.users == u)
        if test[idx].all():
            test[idx[0]] = False
    return data.subset(~test), data.subset(test)


def to_dense(data: Ratings) -> np.ndarray:
    """User-item matrix with np.nan for missing entries."""
    R = np.full((data.n_users, data.n_items), np.nan)
    R[data.users, data.items] = data.ratings
    return R


def rmse(y: np.ndarray, yhat: np.ndarray) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


# ---------------------------------------------------------------- baselines

class GlobalMean:
    """Predict the mean training rating for everyone."""

    def fit(self, data: Ratings) -> "GlobalMean":
        self.mu_ = float(data.ratings.mean())
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return np.full(len(users), self.mu_)


class BiasBaseline:
    """r_hat = mu + b_u + b_i, with L2-regularized biases fit by alternating exact updates.

    Minimizes  sum (r - mu - b_u - b_i)^2 + reg * (sum b_u^2 + sum b_i^2).
    With b_i fixed, the best b_u is sum_i (r_ui - mu - b_i) / (reg + n_u), and symmetrically.
    """

    def __init__(self, reg: float = 5.0, n_iters: int = 10):
        self.reg, self.n_iters = reg, n_iters

    def fit(self, data: Ratings) -> "BiasBaseline":
        u, i, r = data.users, data.items, data.ratings
        self.mu_ = float(r.mean())
        self.bu_ = np.zeros(data.n_users)
        self.bi_ = np.zeros(data.n_items)
        n_u = np.bincount(u, minlength=data.n_users)
        n_i = np.bincount(i, minlength=data.n_items)
        for _ in range(self.n_iters):
            self.bu_ = np.bincount(u, r - self.mu_ - self.bi_[i], data.n_users) / (self.reg + n_u)
            self.bi_ = np.bincount(i, r - self.mu_ - self.bu_[u], data.n_items) / (self.reg + n_i)
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self.mu_ + self.bu_[users] + self.bi_[items]


# ---------------------------------------------------------------- neighbourhood method

class ItemKNN:
    """Item-based collaborative filtering on baseline residuals.

    z_uj = r_uj - baseline_uj. Item similarity is the cosine between item columns of
    the residual matrix (missing entries count as 0). The prediction for (u, i) is

        baseline_ui + sum_j s_ij z_uj / sum_j |s_ij|

    over the k items j that u rated and that are most similar to i.
    """

    def __init__(self, k: int = 20, reg: float = 5.0):
        self.k, self.reg = k, reg

    def fit(self, data: Ratings) -> "ItemKNN":
        self.base_ = BiasBaseline(reg=self.reg).fit(data)
        z = data.ratings - self.base_.predict(data.users, data.items)
        Z = np.zeros((data.n_users, data.n_items))
        Z[data.users, data.items] = z
        norms = np.linalg.norm(Z, axis=0)
        norms[norms == 0] = 1.0
        self.sim_ = (Z.T @ Z) / np.outer(norms, norms)
        np.fill_diagonal(self.sim_, 0.0)
        self.Z_ = Z
        self.rated_ = [np.flatnonzero(data.users == u) for u in range(data.n_users)]
        self.rated_items_ = [data.items[idx] for idx in self.rated_]
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        out = self.base_.predict(users, items)
        for n, (u, i) in enumerate(zip(users, items)):
            js = self.rated_items_[u]
            js = js[js != i]
            if len(js) == 0:
                continue
            s = self.sim_[i, js]
            top = np.argsort(-s, kind="stable")[: self.k]
            s, js = s[top], js[top]
            denom = np.abs(s).sum()
            if denom > 0:
                out[n] += s @ self.Z_[u, js] / denom
        return out


# ---------------------------------------------------------------- matrix factorization

class FunkSVD:
    """Biased matrix factorization trained by stochastic gradient descent.

    r_hat_ui = mu + b_u + b_i + p_u . q_i, minimizing over observed ratings
        sum (r_ui - r_hat_ui)^2 + reg * (b_u^2 + b_i^2 + |p_u|^2 + |q_i|^2).
    One SGD step per rating, in a freshly shuffled order every epoch.
    """

    def __init__(self, n_factors: int = 10, lr: float = 0.03, reg: float = 0.1,
                 n_epochs: int = 30, init_std: float = 0.1, seed: int = 0):
        self.n_factors, self.lr, self.reg = n_factors, lr, reg
        self.n_epochs, self.init_std, self.seed = n_epochs, init_std, seed

    def fit(self, data: Ratings, valid: Ratings | None = None) -> "FunkSVD":
        rng = np.random.default_rng(self.seed)
        self.mu_ = float(data.ratings.mean())
        self.bu_ = np.zeros(data.n_users)
        self.bi_ = np.zeros(data.n_items)
        self.P_ = rng.normal(0, self.init_std, (data.n_users, self.n_factors))
        self.Q_ = rng.normal(0, self.init_std, (data.n_items, self.n_factors))
        self.train_rmse_, self.valid_rmse_ = [], []
        lr, reg = self.lr, self.reg
        for _ in range(self.n_epochs):
            for n in rng.permutation(len(data)):
                u, i, r = data.users[n], data.items[n], data.ratings[n]
                pu, qi = self.P_[u], self.Q_[i]
                e = r - (self.mu_ + self.bu_[u] + self.bi_[i] + pu @ qi)
                self.bu_[u] += lr * (e - reg * self.bu_[u])
                self.bi_[i] += lr * (e - reg * self.bi_[i])
                self.P_[u], self.Q_[i] = pu + lr * (e * qi - reg * pu), qi + lr * (e * pu - reg * qi)
            self.train_rmse_.append(rmse(data.ratings, self.predict(data.users, data.items)))
            if valid is not None:
                self.valid_rmse_.append(rmse(valid.ratings, self.predict(valid.users, valid.items)))
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return (self.mu_ + self.bu_[users] + self.bi_[items]
                + np.einsum("nk,nk->n", self.P_[users], self.Q_[items]))


def als_objective(data: Ratings, mu: float, P: np.ndarray, Q: np.ndarray, reg: float) -> float:
    """sum over observed (r - mu - p_u.q_i)^2 + reg * (|P|_F^2 + |Q|_F^2)."""
    pred = mu + np.einsum("nk,nk->n", P[data.users], Q[data.items])
    return float(((data.ratings - pred) ** 2).sum() + reg * ((P ** 2).sum() + (Q ** 2).sum()))


def als_solve_side(index: np.ndarray, other: np.ndarray, other_factors: np.ndarray,
                   target: np.ndarray, n_rows: int, reg: float) -> np.ndarray:
    """Exact ridge solution for every row of one factor matrix with the other one fixed.

    For row a with observations (other id b, target t):  x_a = (Y_a^T Y_a + reg I)^-1 Y_a^T t_a,
    where Y_a stacks the fixed factor rows of the b's that a interacted with.
    """
    k = other_factors.shape[1]
    X = np.zeros((n_rows, k))
    eye = reg * np.eye(k)
    order = np.argsort(index, kind="stable")
    bounds = np.searchsorted(index[order], np.arange(n_rows + 1))
    for a in range(n_rows):
        sel = order[bounds[a]:bounds[a + 1]]
        if len(sel) == 0:
            continue
        Y = other_factors[other[sel]]
        X[a] = np.linalg.solve(Y.T @ Y + eye, Y.T @ target[sel])
    return X


class ALS:
    """Matrix factorization by alternating least squares.

    r_hat_ui = mu + p_u . q_i. With Q fixed, each p_u is a small ridge regression
    (solved exactly); then the same for each q_i with P fixed. Every half-step can
    only lower the objective, so it decreases monotonically.
    """

    def __init__(self, n_factors: int = 10, reg: float = 3.0, n_iters: int = 10, seed: int = 0):
        self.n_factors, self.reg, self.n_iters, self.seed = n_factors, reg, n_iters, seed

    def fit(self, data: Ratings) -> "ALS":
        rng = np.random.default_rng(self.seed)
        self.mu_ = float(data.ratings.mean())
        t = data.ratings - self.mu_
        self.P_ = rng.normal(0, 0.1, (data.n_users, self.n_factors))
        self.Q_ = rng.normal(0, 0.1, (data.n_items, self.n_factors))
        self.objective_ = [als_objective(data, self.mu_, self.P_, self.Q_, self.reg)]
        for _ in range(self.n_iters):
            self.P_ = als_solve_side(data.users, data.items, self.Q_, t, data.n_users, self.reg)
            self.Q_ = als_solve_side(data.items, data.users, self.P_, t, data.n_items, self.reg)
            self.objective_.append(als_objective(data, self.mu_, self.P_, self.Q_, self.reg))
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self.mu_ + np.einsum("nk,nk->n", self.P_[users], self.Q_[items])


# ---------------------------------------------------------------- ranking

def recommend_top_k(model, user: int, n_items: int, exclude: np.ndarray, k: int = 10) -> np.ndarray:
    """The k highest-scoring items for `user`, skipping the items in `exclude` (already seen)."""
    items = np.arange(n_items)
    scores = model.predict(np.full(n_items, user), items)
    scores[exclude] = -np.inf
    return np.argsort(-scores, kind="stable")[:k]


def precision_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """Fraction of the top-k recommendations that are relevant."""
    return sum(int(i in relevant) for i in recommended[:k]) / k


def recall_at_k(recommended: np.ndarray, relevant: set, k: int) -> float:
    """Fraction of the relevant items that appear in the top k."""
    if not relevant:
        return 0.0
    return sum(int(i in relevant) for i in recommended[:k]) / len(relevant)


def dcg_at_k(gains: np.ndarray, k: int) -> float:
    """sum_{pos=1..k} gain_pos / log2(pos + 1), gains given in ranked order."""
    g = np.asarray(gains, dtype=float)[:k]
    return float((g / np.log2(np.arange(2, len(g) + 2))).sum())


def ndcg_at_k(gains_in_ranked_order: np.ndarray, all_gains: np.ndarray, k: int) -> float:
    """DCG@k of the ranking divided by the DCG@k of the best possible ranking of all_gains."""
    ideal = dcg_at_k(np.sort(np.asarray(all_gains, dtype=float))[::-1], k)
    return dcg_at_k(gains_in_ranked_order, k) / ideal if ideal > 0 else 0.0


def evaluate_ranking(model, train: Ratings, test: Ratings, k: int = 10,
                     threshold: float = 4.0) -> dict[str, float]:
    """Mean precision@k, recall@k and NDCG@k over users with at least one relevant test item.

    Relevant = a test rating >= threshold. Candidates = every item the user has not rated
    in training. NDCG uses the test rating as the gain (0 for items the user never rated).
    """
    seen = [train.items[train.users == u] for u in range(train.n_users)]
    precs, recs, ndcgs = [], [], []
    for u in range(train.n_users):
        mask = test.users == u
        gains = np.zeros(train.n_items)
        gains[test.items[mask]] = test.ratings[mask]
        relevant = set(test.items[mask & (test.ratings >= threshold)].tolist())
        if not relevant:
            continue
        top = recommend_top_k(model, u, train.n_items, seen[u], k)
        precs.append(precision_at_k(top, relevant, k))
        recs.append(recall_at_k(top, relevant, k))
        rel_gain = np.where(gains >= threshold, gains, 0.0)
        ndcgs.append(ndcg_at_k(rel_gain[top], np.delete(rel_gain, seen[u]), k))
    return {"precision": float(np.mean(precs)), "recall": float(np.mean(recs)),
            "ndcg": float(np.mean(ndcgs)), "users": len(precs)}


class Popularity:
    """Score each item by how many training ratings >= threshold it received."""

    def __init__(self, threshold: float = 4.0):
        self.threshold = threshold

    def fit(self, data: Ratings) -> "Popularity":
        liked = data.ratings >= self.threshold
        self.count_ = np.bincount(data.items[liked], minlength=data.n_items).astype(float)
        return self

    def predict(self, users: np.ndarray, items: np.ndarray) -> np.ndarray:
        return self.count_[items]
