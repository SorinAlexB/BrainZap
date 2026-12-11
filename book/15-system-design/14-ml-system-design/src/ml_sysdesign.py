"""Small simulations for ML system design: training/serving skew in fraud
detection, alert budgets, a two-stage recommender, feedback loops, and the
cost of batch versus online prediction."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# Fraud: synthetic card transactions
# ---------------------------------------------------------------------------


def make_transactions(n_cards: int = 3000, days: int = 6, fraud_rate: float = 0.02,
                      seed: int = 0) -> pd.DataFrame:
    """One row per card transaction, sorted by time (minutes since start).

    Ordinary use: about 3 transactions per card per day at random times.
    On a compromised card-day, a thief makes 3-8 transactions within 30 minutes,
    with larger amounts. `is_fraud` is the label.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for day in range(days):
        start = day * 1440
        n_legit = rng.poisson(3, size=n_cards)
        for card in range(n_cards):
            for _ in range(n_legit[card]):
                rows.append((card, start + rng.uniform(0, 1440), rng.lognormal(3.0, 1.0), 0))
        compromised = np.flatnonzero(rng.random(n_cards) < fraud_rate)
        for card in compromised:
            t0 = start + rng.uniform(0, 1440 - 30)
            for _ in range(rng.integers(3, 9)):
                rows.append((int(card), t0 + rng.uniform(0, 30), rng.lognormal(4.0, 1.0), 1))
    df = pd.DataFrame(rows, columns=["card", "t", "amount", "is_fraud"])
    df = df.sort_values("t", kind="stable").reset_index(drop=True)
    df["day"] = (df["t"] // 1440).astype(int)
    return df


def count_in_past(df: pd.DataFrame, minutes: float) -> np.ndarray:
    """Point-in-time feature: this card's transactions in the `minutes` before each row
    (strictly earlier, so the current transaction is not counted)."""
    out = np.zeros(len(df), dtype=int)
    for _, idx in df.groupby("card").indices.items():
        t = df["t"].to_numpy()[idx]                # already sorted by time
        lo = np.searchsorted(t, t - minutes, side="left")
        out[idx] = np.arange(len(idx)) - lo
    return out


def count_so_far_today(df: pd.DataFrame) -> np.ndarray:
    """What an online system can know at transaction time: this card's earlier
    transactions on the same day."""
    return df.groupby(["card", "day"]).cumcount().to_numpy()


def count_whole_day(df: pd.DataFrame) -> np.ndarray:
    """What a nightly batch job computes: all of this card's transactions that day,
    including ones that happen after the row. Using it for training leaks the future."""
    return df.groupby(["card", "day"])["t"].transform("size").to_numpy() - 1


def feature_parity(offline: np.ndarray, online: np.ndarray, tol: float = 1e-9) -> float:
    """Fraction of rows where the feature logged at serving time differs from the
    value the training pipeline computes for the same row."""
    offline, online = np.asarray(offline, float), np.asarray(online, float)
    return float(np.mean(np.abs(offline - online) > tol))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    """Area under the precision-recall curve as a step function (as in scikit-learn):
    mean of precision at the rank of each positive. Ties are broken by order."""
    y = np.asarray(y)
    order = np.argsort(-np.asarray(score), kind="stable")
    hits = y[order] == 1
    if not hits.any():
        return 0.0
    precision_at_k = np.cumsum(hits) / np.arange(1, len(y) + 1)
    return float(precision_at_k[hits].mean())


def alert_budget_metrics(y: np.ndarray, score: np.ndarray, budget: int) -> dict[str, float]:
    """Flag the `budget` highest scores for review. Precision and recall of those alerts."""
    y = np.asarray(y)
    top = np.argsort(-np.asarray(score), kind="stable")[:budget]
    caught = int(y[top].sum())
    return {"alerts": len(top), "caught": caught,
            "precision": caught / max(len(top), 1), "recall": caught / max(int(y.sum()), 1)}


def best_cost_threshold(y: np.ndarray, p: np.ndarray, cost_fp: float, cost_fn: float) -> float:
    """Threshold on predicted probability p that minimises total cost on (y, p).

    With calibrated probabilities theory says flag when p * cost_fn > (1 - p) * cost_fp,
    i.e. p > cost_fp / (cost_fp + cost_fn); this searches the observed values instead.
    """
    y, p = np.asarray(y), np.asarray(p)
    candidates = np.unique(np.concatenate([[0.0], p, [1.0 + 1e-12]]))
    best_t, best_cost = 1.0, np.inf
    for t in candidates:
        flag = p >= t
        cost = cost_fp * np.sum(flag & (y == 0)) + cost_fn * np.sum(~flag & (y == 1))
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t


# ---------------------------------------------------------------------------
# Recommender: two-stage funnel
# ---------------------------------------------------------------------------


def make_catalogue(n_items: int = 20_000, n_users: int = 200, dim: int = 16, seed: int = 0):
    """Unit-norm user and item embeddings plus per-item quality and freshness.

    The "true" relevance a full ranking model would compute is
    u . v + 0.5 * quality + 0.3 * fresh, so the embedding dot product alone
    (what cheap retrieval uses) is a good but imperfect proxy.
    """
    rng = np.random.default_rng(seed)
    items = rng.normal(size=(n_items, dim))
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    users = rng.normal(size=(n_users, dim))
    users /= np.linalg.norm(users, axis=1, keepdims=True)
    quality = rng.normal(0, 0.3, size=n_items)
    fresh = (rng.random(n_items) < 0.1).astype(float)
    return users, items, quality, fresh


def full_relevance(user: np.ndarray, items, quality, fresh) -> np.ndarray:
    return items @ user + 0.5 * quality + 0.3 * fresh


def top_k_indices(scores: np.ndarray, k: int) -> np.ndarray:
    """Indices of the k largest scores, largest first. O(n) selection, then a sort of k."""
    k = min(k, len(scores))
    part = np.argpartition(-scores, k - 1)[:k]
    return part[np.argsort(-scores[part], kind="stable")]


def two_stage(user, items, quality, fresh, n_candidates: int, k: int = 10) -> tuple[np.ndarray, int]:
    """Retrieve n_candidates by dot product, then rank only those with the full model.

    Returns (top-k item ids, number of full-model scores computed)."""
    cand = top_k_indices(items @ user, n_candidates)
    scores = full_relevance(user, items[cand], quality[cand], fresh[cand])
    return cand[top_k_indices(scores, k)], len(cand)


def funnel_recall(users, items, quality, fresh, n_candidates: int, k: int = 10) -> float:
    """Average fraction of the exhaustive top-k that the two-stage funnel also returns."""
    hits = 0
    for u in users:
        exact = set(top_k_indices(full_relevance(u, items, quality, fresh), k).tolist())
        got, _ = two_stage(u, items, quality, fresh, n_candidates, k)
        hits += len(exact & set(got.tolist()))
    return hits / (k * len(users))


# ---------------------------------------------------------------------------
# Feedback loops
# ---------------------------------------------------------------------------


def simulate_feedback_loop(true_ctr: np.ndarray, seen_before: int, rounds: int, slots: int,
                           epsilon: float, seed: int = 0) -> dict[str, float]:
    """A recommender shows `slots` items per round, ranked by estimated click rate,
    and learns only from what it shows.

    Only the first `seen_before` items have any history; the rest start with an
    estimate of 0 and, without exploration, are never shown, so never learned.
    With probability `epsilon` each slot shows a random item instead (exploration).
    Returns total clicks and how many of the truly best `slots` items the final
    ranking puts in its top `slots`.
    """
    rng = np.random.default_rng(seed)
    n = len(true_ctr)
    shows = np.zeros(n)
    clicks = np.zeros(n)
    shows[:seen_before] = 50                                  # legacy log
    clicks[:seen_before] = rng.binomial(50, true_ctr[:seen_before])
    total = 0
    for _ in range(rounds):
        est = np.divide(clicks, shows, out=np.zeros(n), where=shows > 0)
        chosen = list(top_k_indices(est, slots))
        for s in range(slots):
            if rng.random() < epsilon:
                chosen[s] = int(rng.integers(n))
        for i in chosen:
            c = rng.random() < true_ctr[i]
            shows[i] += 1
            clicks[i] += c
            total += c
    est = np.divide(clicks, shows, out=np.zeros(n), where=shows > 0)
    best = set(top_k_indices(true_ctr, slots).tolist())
    found = len(best & set(top_k_indices(est, slots).tolist()))
    return {"clicks": int(total), "best_found": found, "items_ever_shown": int((shows > 0).sum())}


# ---------------------------------------------------------------------------
# Batch versus online prediction
# ---------------------------------------------------------------------------


def prediction_workload(n_users: float, daily_active: float, requests_per_active: float,
                        refresh_per_day: float = 1.0) -> dict[str, float]:
    """Predictions per day under batch (score every user `refresh_per_day` times)
    versus online (score on each request), and the share of batch work never used."""
    batch = n_users * refresh_per_day
    used = n_users * daily_active                 # users who show up and see a prediction
    online = used * requests_per_active
    return {"batch_predictions": batch, "online_predictions": online,
            "batch_wasted_fraction": 1 - min(used, batch) / batch,
            "batch_max_staleness_h": 24 / refresh_per_day}


# ---------------------------------------------------------------------------
# Capacity estimates
# ---------------------------------------------------------------------------


def capacity_plan(daily_requests: float, peak_to_average: float, service_time_s: float,
                  cores_per_server: int, target_utilisation: float = 0.5) -> dict[str, float]:
    """Servers needed for an online model.

    average QPS = daily_requests / 86,400; peak QPS = average * peak_to_average.
    Little's law: requests in flight = peak QPS * service time. Each server can keep
    cores_per_server * target_utilisation of them busy at once (headroom, see 15.11).
    """
    avg_qps = daily_requests / 86_400
    peak_qps = avg_qps * peak_to_average
    in_flight = peak_qps * service_time_s
    usable_per_server = cores_per_server * target_utilisation
    return {"avg_qps": avg_qps, "peak_qps": peak_qps, "in_flight": in_flight,
            "servers": float(math.ceil(in_flight / usable_per_server))}


def embedding_table_bytes(n_items: float, dim: int, bytes_per_value: int = 4) -> float:
    """Memory for one dense float table: n_items * dim * bytes_per_value."""
    return n_items * dim * bytes_per_value


def observed_positive_rate(true_rate: float, mean_delay_days: float, age_days: float) -> float:
    """Share of events that are labelled positive so far, for events `age_days` old,
    when each true positive is confirmed after an exponentially distributed delay
    (mean `mean_delay_days`), for example a chargeback. Young events look cleaner than they are."""
    return true_rate * (1.0 - math.exp(-age_days / mean_delay_days))


def window_positive_rate(true_rate: float, mean_delay_days: float, window_days: float) -> float:
    """Average of observed_positive_rate over event ages uniform on [0, window_days]:
    the label rate of the freshest `window_days` of data, in closed form."""
    d, w = mean_delay_days, window_days
    return true_rate * (1.0 - d / w * (1.0 - math.exp(-w / d)))


# ---------------------------------------------------------------------------
# Engagement versus exposure diversity (maximal marginal relevance)
# ---------------------------------------------------------------------------


def make_topic_feed(n_items: int = 3000, n_users: int = 300, n_topics: int = 8, dim: int = 16, seed: int = 0):
    """Items clustered in topics, and users whose tastes are mostly one or two topics.

    Returns (users, items, topic_of_item): unit vectors for users and items. A user's vector is
    the normalised mix of the topic centres with Dirichlet(0.3) weights, so most users lean on
    one or two topics; an item is its topic's centre plus noise.
    """
    rng = np.random.default_rng(seed)
    centres = rng.normal(size=(n_topics, dim))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    topic = rng.integers(n_topics, size=n_items)
    items = centres[topic] + 0.6 * rng.normal(size=(n_items, dim)) / np.sqrt(dim) * 2
    items /= np.linalg.norm(items, axis=1, keepdims=True)
    weights = rng.dirichlet(np.full(n_topics, 0.3), size=n_users)
    users = weights @ centres
    users /= np.linalg.norm(users, axis=1, keepdims=True)
    return users, items, topic


def click_probability(relevance: np.ndarray) -> np.ndarray:
    """Chance a user clicks an item shown to them: a logistic function of cosine relevance, 50% at 0.8."""
    return 1.0 / (1.0 + np.exp(-12.0 * (relevance - 0.8)))


def mmr_rerank(relevance: np.ndarray, item_vectors: np.ndarray, k: int, lam: float) -> list[int]:
    """Pick k items greedily by (1 - lam) * relevance - lam * (largest similarity to an item already picked).

    Maximal marginal relevance (Carbonell and Goldstein 1998). With lam = 0 this is plain top-k by
    relevance; with lam = 1 only novelty counts after the first item. `item_vectors` are unit
    vectors, so similarity is a dot product.
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lam must be in [0, 1]")
    chosen: list[int] = []
    max_sim = np.full(len(relevance), -np.inf)
    taken = np.zeros(len(relevance), dtype=bool)
    for _ in range(min(k, len(relevance))):
        penalty = np.where(np.isfinite(max_sim), max_sim, 0.0)
        score = (1 - lam) * relevance - lam * penalty
        score[taken] = -np.inf
        i = int(np.argmax(score))                          # first index wins ties, like a stable sort
        chosen.append(i)
        taken[i] = True
        max_sim = np.maximum(max_sim, item_vectors @ item_vectors[i])
    return chosen


def topic_entropy(topics: np.ndarray) -> float:
    """Shannon entropy (nats) of the topic shares in one list of shown items."""
    _, counts = np.unique(topics, return_counts=True)
    p = counts / counts.sum()
    return float(-(p * np.log(p)).sum())


def feed_tradeoff(users, items, topic, lam: float, k: int = 10, n_candidates: int = 200) -> dict[str, float]:
    """Average over users: expected clicks per feed, topic entropy of the feed, share seeing >= 3 topics."""
    clicks, ent, three = [], [], []
    for u in users:
        rel_all = items @ u
        cand = top_k_indices(rel_all, n_candidates)
        picked = cand[mmr_rerank(rel_all[cand], items[cand], k, lam)]
        clicks.append(click_probability(rel_all[picked]).sum())
        ent.append(topic_entropy(topic[picked]))
        three.append(len(set(topic[picked].tolist())) >= 3)
    return {"clicks": float(np.mean(clicks)), "entropy": float(np.mean(ent)), "three_topics": float(np.mean(three))}
