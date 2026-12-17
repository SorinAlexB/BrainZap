"""A production-shaped recommender on implicit feedback.

- `make_interactions` simulates who clicked what, and when: users pick items in proportion to
  item popularity times exp(taste match), never the same item twice. The true taste match is kept
  so that online experiments can be simulated.
- `time_split` holds out the last days, as a deployed system would face them.
- `BPR` learns user and item vectors from clicks only, by ranking a clicked item above a
  sampled unclicked one (Bayesian personalized ranking).
- `retrieve`, `ranker_features` and `TwoStage` build the usual two-stage system: a cheap
  candidate generator returns a few hundred items, a gradient-boosted ranker orders them.
- `coverage`, `novelty` and `diversity` measure what accuracy metrics miss.
- `ab_test` and `team_draft_interleave` compare two rankers on simulated users.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier


# ---------------------------------------------------------------- data

@dataclass
class Interactions:
    users: np.ndarray       # (n,) int
    items: np.ndarray       # (n,) int
    days: np.ndarray        # (n,) int, day of the click
    n_users: int
    n_items: int
    genre: np.ndarray       # (n_items,) int, a content attribute
    affinity: np.ndarray    # (n_users, n_items) true taste match (simulation only)
    log_pop: np.ndarray     # (n_items,) true log popularity (simulation only)
    release: np.ndarray     # (n_items,) day the item became available (catalogue data, known in advance)
    content: np.ndarray     # (n_items, d) noisy content vector, e.g. from the item's text (catalogue data)

    def subset(self, mask: np.ndarray) -> "Interactions":
        return Interactions(self.users[mask], self.items[mask], self.days[mask], self.n_users, self.n_items,
                            self.genre, self.affinity, self.log_pop, self.release, self.content)

    def seen(self) -> list[np.ndarray]:
        order = np.argsort(self.users, kind="stable")
        bounds = np.searchsorted(self.users[order], np.arange(self.n_users + 1))
        return [self.items[order[bounds[u]:bounds[u + 1]]] for u in range(self.n_users)]


def make_interactions(n_users: int = 1000, n_items: int = 500, rank: int = 6, n_genres: int = 8,
                      n_days: int = 60, clicks: tuple[int, int] = (8, 60), taste: float = 1.5,
                      new_share: float = 0.3, fresh_boost: float = 2.5, fresh_days: float = 7.0, content_noise: float = 0.7,
                      seed: int = 0) -> Interactions:
    """Clicks spread over n_days. On day d, P(item) ~ popularity_i * exp(taste * u . v_i + freshness),
    over items released by day d and not yet clicked by the user. A share of the catalogue is
    released during the period, and a new item gets a boost that fades over about fresh_days."""
    r = np.random.default_rng(seed)
    centres = r.normal(0, 1, (n_genres, rank))
    genre = r.integers(0, n_genres, n_items)
    V = centres[genre] + r.normal(0, 0.6, (n_items, rank))
    U = r.normal(0, 1, (n_users, rank))
    affinity = (U @ V.T) / np.sqrt(rank)
    log_pop = -0.9 * np.log(r.permutation(n_items) + 1.0)
    release = np.where(r.random(n_items) < new_share, r.integers(1, n_days, n_items), -1000)
    us, its, ds = [], [], []
    for u in range(n_users):
        m = int(r.integers(clicks[0], clicks[1] + 1))
        days = np.sort(r.integers(0, n_days, m))
        taken = np.zeros(n_items, dtype=bool)
        base = log_pop + taste * affinity[u]
        for d in days:
            age = d - release
            logit = base + fresh_boost * np.exp(-np.maximum(age, 0) / fresh_days)
            w = np.where((age >= 0) & ~taken, np.exp(logit - logit.max()), 0.0)
            i = int(r.choice(n_items, p=w / w.sum()))
            taken[i] = True
            us.append(u); its.append(i); ds.append(int(d))
    content = V + r.normal(0, content_noise, V.shape)
    return Interactions(np.array(us), np.array(its), np.array(ds), n_users, n_items,
                        genre, affinity, log_pop, release, content)


def time_split(data: Interactions, cutoff: int) -> tuple[Interactions, Interactions]:
    """Train on days < cutoff, test on days >= cutoff."""
    return data.subset(data.days < cutoff), data.subset(data.days >= cutoff)


# ---------------------------------------------------------------- models

class PopularityModel:
    def fit(self, data: Interactions) -> "PopularityModel":
        self.count_ = np.bincount(data.items, minlength=data.n_items).astype(float)
        return self

    def scores(self, user: int) -> np.ndarray:
        return self.count_.copy()


class BPR:
    """Bayesian personalized ranking (Rendle et al. 2009), trained by mini-batch SGD.

    For a click (u, i) and a random item j the user did not click, maximise
    log sigmoid(x_ui - x_uj), with x_ui = b_i + p_u . q_i, plus L2 regularisation.
    """

    def __init__(self, n_factors: int = 16, lr: float = 0.05, reg: float = 0.01, n_epochs: int = 30,
                 batch: int = 512, seed: int = 0):
        self.n_factors, self.lr, self.reg, self.n_epochs, self.batch, self.seed = n_factors, lr, reg, n_epochs, batch, seed

    def fit(self, data: Interactions) -> "BPR":
        r = np.random.default_rng(self.seed)
        self.P_ = r.normal(0, 0.1, (data.n_users, self.n_factors))
        self.Q_ = r.normal(0, 0.1, (data.n_items, self.n_factors))
        self.b_ = np.zeros(data.n_items)
        clicked = np.zeros((data.n_users, data.n_items), dtype=bool)
        clicked[data.users, data.items] = True
        n = len(data.users)
        self.loss_ = []
        for _ in range(self.n_epochs):
            order = r.permutation(n)
            total = 0.0
            for start in range(0, n, self.batch):
                idx = order[start:start + self.batch]
                u, i = data.users[idx], data.items[idx]
                j = r.integers(0, data.n_items, len(idx))
                ok = ~clicked[u, j]                                  # resample-free: drop accidental positives
                u, i, j = u[ok], i[ok], j[ok]
                pu, qi, qj = self.P_[u], self.Q_[i], self.Q_[j]
                x = self.b_[i] - self.b_[j] + np.einsum("nk,nk->n", pu, qi - qj)
                g = 1.0 / (1.0 + np.exp(x))                          # d/dx log sigmoid(x) = sigmoid(-x)
                total += float(np.sum(np.logaddexp(0, -x)))
                np.add.at(self.P_, u, self.lr * (g[:, None] * (qi - qj) - self.reg * pu))
                np.add.at(self.Q_, i, self.lr * (g[:, None] * pu - self.reg * qi))
                np.add.at(self.Q_, j, self.lr * (-g[:, None] * pu - self.reg * qj))
                np.add.at(self.b_, i, self.lr * (g - self.reg * self.b_[i]))
                np.add.at(self.b_, j, self.lr * (-g - self.reg * self.b_[j]))
            self.loss_.append(total / n)
        return self

    def scores(self, user: int) -> np.ndarray:
        return self.b_ + self.Q_ @ self.P_[user]


# ---------------------------------------------------------------- two-stage system

def top_n(scores: np.ndarray, exclude: np.ndarray, n: int) -> np.ndarray:
    s = scores.astype(float).copy()
    s[exclude] = -np.inf
    n = min(n, int(np.isfinite(s).sum()))
    part = np.argpartition(-s, n - 1)[:n]
    return part[np.argsort(-s[part], kind="stable")]


def retrieve(model, user: int, exclude: np.ndarray, n: int = 100, trending: np.ndarray | None = None,
             n_trending: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Candidate generation: the n best items by the cheap model, plus (optionally) the n_trending
    items with the most recent clicks: a second source that catches what the model is slow to learn.
    Returns the candidates and the model's score for each."""
    s = model.scores(user)
    cand = top_n(s, exclude, n)
    if n_trending:
        extra = top_n(trending, np.concatenate([exclude, cand]), n_trending)
        cand = np.concatenate([cand, extra])
    return cand, s[cand]


def trending_counts(history: Interactions, recent_days: int = 7) -> np.ndarray:
    last = history.days.max()
    return np.bincount(history.items[history.days > last - recent_days], minlength=history.n_items).astype(float)


def ranker_features(history: Interactions, user: int, cand: np.ndarray, cand_scores: np.ndarray,
                    seen_u: np.ndarray, recent_days: int = 7) -> np.ndarray:
    """One row per candidate: retrieval score and rank, item popularity overall and recent,
    days since the item's release, how well the item's content vector matches the mean content
    of the user's history, how much of that history is in the item's genre, and how active the user is."""
    last = history.days.max()
    pop = np.log1p(np.bincount(history.items, minlength=history.n_items))
    recent = np.log1p(np.bincount(history.items[history.days > last - recent_days], minlength=history.n_items))
    genre_share = np.bincount(history.genre[seen_u], minlength=history.genre.max() + 1) / max(len(seen_u), 1)
    age = np.minimum(last + 1 - history.release[cand], 60)
    taste = history.content[seen_u].mean(axis=0) if len(seen_u) else np.zeros(history.content.shape[1])
    content_match = history.content[cand] @ taste
    return np.column_stack([cand_scores, np.arange(len(cand)), pop[cand], recent[cand], age, content_match,
                            genre_share[history.genre[cand]], np.full(len(cand), np.log1p(len(seen_u)))])


class TwoStage:
    """Retriever fitted on an early window; ranker trained to predict clicks in the window after it.

    fit(train, label_days): the retriever is fitted on train days < (end - label_days) and the
    ranker learns which retrieved candidates were clicked in the last label_days of train. Then the
    retriever is refitted on all of train for serving.
    """

    def __init__(self, make_retriever, n_candidates: int = 100, n_trending: int = 20, label_days: int = 10,
                 seed: int = 0):
        self.make_retriever, self.n_candidates, self.n_trending = make_retriever, n_candidates, n_trending
        self.label_days, self.seed = label_days, seed

    def fit(self, train: Interactions) -> "TwoStage":
        end = train.days.max() + 1
        hist, label = time_split(train, end - self.label_days)
        retr = self.make_retriever().fit(hist)
        seen, trend = hist.seen(), trending_counts(hist)
        X, y = [], []
        for u in range(train.n_users):
            future = set(label.items[label.users == u].tolist())
            if not future or len(seen[u]) == 0:
                continue
            cand, sc = retrieve(retr, u, seen[u], self.n_candidates, trend, self.n_trending)
            X.append(ranker_features(hist, u, cand, sc, seen[u]))
            y.append(np.isin(cand, list(future)))
        self.ranker_ = HistGradientBoostingClassifier(max_iter=150, learning_rate=0.05, max_leaf_nodes=15,
                                                      random_state=self.seed).fit(np.vstack(X), np.concatenate(y))
        self.history_ = train
        self.retriever_ = self.make_retriever().fit(train)
        self.seen_ = train.seen()
        self.trend_ = trending_counts(train)
        return self

    def recommend(self, user: int, k: int = 10) -> np.ndarray:
        cand, sc = retrieve(self.retriever_, user, self.seen_[user], self.n_candidates, self.trend_, self.n_trending)
        p = self.ranker_.predict_proba(ranker_features(self.history_, user, cand, sc, self.seen_[user]))[:, 1]
        return cand[np.argsort(-p, kind="stable")[:k]]


# ---------------------------------------------------------------- evaluation

def recommend_lists(model, train: Interactions, users, k: int = 10) -> dict[int, np.ndarray]:
    if hasattr(model, "recommend"):
        return {u: model.recommend(u, k) for u in users}
    seen = train.seen()
    return {u: top_n(model.scores(u), seen[u], k) for u in users}


def ranking_report(lists: dict[int, np.ndarray], test: Interactions, train: Interactions, k: int = 10) -> dict[str, float]:
    """Recall@k and NDCG@k (binary gains) against test clicks, plus coverage, novelty and diversity."""
    recalls, ndcgs = [], []
    disc = 1.0 / np.log2(np.arange(2, k + 2))
    for u, rec in lists.items():
        truth = set(test.items[test.users == u].tolist())
        if not truth:
            continue
        hits = np.array([i in truth for i in rec[:k]], dtype=float)
        recalls.append(hits.sum() / min(len(truth), k))
        ndcgs.append((hits * disc[:len(hits)]).sum() / disc[:min(len(truth), k)].sum())
    return {"recall": float(np.mean(recalls)), "ndcg": float(np.mean(ndcgs)),
            "coverage": coverage(lists, train.n_items), "novelty": novelty(lists, train),
            "diversity": diversity(lists, train.genre), "users": len(recalls)}


def coverage(lists: dict[int, np.ndarray], n_items: int) -> float:
    """Fraction of the catalogue that appears in at least one list."""
    return len(set(np.concatenate(list(lists.values())).tolist())) / n_items


def novelty(lists: dict[int, np.ndarray], train: Interactions) -> float:
    """Mean self-information -log2(share of users who clicked the item): higher = less obvious items."""
    share = (np.bincount(train.items, minlength=train.n_items) + 1) / (train.n_users + 1)
    return float(np.mean([-np.log2(share[rec]).mean() for rec in lists.values()]))


def diversity(lists: dict[int, np.ndarray], genre: np.ndarray) -> float:
    """Mean number of distinct genres per list."""
    return float(np.mean([len(set(genre[rec].tolist())) for rec in lists.values()]))


# ---------------------------------------------------------------- online experiments

def click_probs(data: Interactions, user: int, items: np.ndarray, day: int | None = None,
                examine: float = 0.85, offset: float = -1.0) -> np.ndarray:
    """Position-biased click model on the same utility that generated the data:
    P(click at position k) = examine^k * sigmoid(log popularity + 1.5 * taste match + freshness + offset)."""
    day = int(data.days.max()) + 1 if day is None else day
    age = day - data.release[items]
    fresh = np.where(age >= 0, 2.5 * np.exp(-np.maximum(age, 0) / 7.0), -np.inf)
    utility = data.log_pop[items] + 1.5 * data.affinity[user, items] + fresh + offset
    return examine ** np.arange(len(items)) / (1.0 + np.exp(-utility))


def ab_test(lists_a: dict, lists_b: dict, data: Interactions, n_sessions: int, day: int | None = None,
            seed: int = 0) -> tuple[float, float]:
    """Each session: a random user, a coin decides A or B, clicks are simulated.
    Returns (mean clicks B - mean clicks A, two-sided z-test p-value)."""
    from math import erf, sqrt
    r = np.random.default_rng(seed)
    users = np.array(list(lists_a))
    clicks = {0: [], 1: []}
    for _ in range(n_sessions):
        u = int(r.choice(users))
        arm = int(r.integers(0, 2))
        rec = (lists_a, lists_b)[arm][u]
        clicks[arm].append(float((r.random(len(rec)) < click_probs(data, u, rec, day)).sum()))
    a, b = np.array(clicks[0]), np.array(clicks[1])
    diff = b.mean() - a.mean()
    se = np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b))
    p = 2 * (1 - 0.5 * (1 + erf(abs(diff / se) / sqrt(2))))
    return float(diff), float(p)


def team_draft_interleave(a: np.ndarray, b: np.ndarray, k: int, r: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Team-draft interleaving: in each round a coin decides which ranker picks first; each picks its
    best item not yet shown. Returns the merged list and the team (0 = A, 1 = B) of each slot."""
    shown, team = [], []
    ia = ib = 0
    while len(shown) < k:
        order = (0, 1) if r.random() < 0.5 else (1, 0)
        for t in order:
            if len(shown) >= k:
                break
            src, pos = (a, ia) if t == 0 else (b, ib)
            while pos < len(src) and src[pos] in shown:
                pos += 1
            if pos < len(src):
                shown.append(int(src[pos])); team.append(t); pos += 1
            if t == 0:
                ia = pos
            else:
                ib = pos
        if ia >= len(a) and ib >= len(b):
            break
    return np.array(shown), np.array(team)


def interleaving_test(lists_a: dict, lists_b: dict, data: Interactions, n_sessions: int, k: int = 10,
                      day: int | None = None, seed: int = 0) -> tuple[float, float]:
    """Every session sees one interleaved list; the ranker whose items got more clicks wins it.
    Returns (share of decided sessions won by B, two-sided sign-test p-value)."""
    from math import erf, sqrt
    r = np.random.default_rng(seed)
    users = np.array(list(lists_a))
    wins_a = wins_b = 0
    for _ in range(n_sessions):
        u = int(r.choice(users))
        shown, team = team_draft_interleave(lists_a[u], lists_b[u], k, r)
        c = r.random(len(shown)) < click_probs(data, u, shown, day)
        ca, cb = int(c[team == 0].sum()), int(c[team == 1].sum())
        wins_a += ca > cb
        wins_b += cb > ca
    n = wins_a + wins_b
    if n == 0:
        return 0.5, 1.0
    z = (wins_b - n / 2) / np.sqrt(n / 4)
    return wins_b / n, float(2 * (1 - 0.5 * (1 + erf(abs(z) / sqrt(2)))))
