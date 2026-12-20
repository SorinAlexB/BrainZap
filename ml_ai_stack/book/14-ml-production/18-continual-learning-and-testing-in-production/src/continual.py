"""Continual learning and testing in production, simulated: a drifting data stream, static versus
retrained models, stateless retraining versus stateful fine-tuning, the value of data freshness, canary
releases with automatic rollback, A/B tests with power calculations, team-draft interleaving for rankers,
and Thompson-sampling bandits for routing traffic between models. Chapter 14.18."""
from __future__ import annotations

import math

import numpy as np


# ---------------------------------------------------------------- a drifting stream
def drifting_stream(days: int = 60, per_day: int = 500, d: int = 5, drift_per_day: float = 0.03,
                    jump_day: int | None = 40, seed: int = 0):
    """Daily batches (X, y). The true decision boundary rotates a little every day (gradual concept drift),
    and on jump_day a new user segment arrives whose features are shifted (a sudden covariate and concept
    shift)."""
    rng = np.random.default_rng(seed)
    w = rng.normal(size=d)
    w /= np.linalg.norm(w)
    turn = rng.normal(size=d)
    turn -= turn @ w * w
    turn /= np.linalg.norm(turn)
    out = []
    for day in range(days):
        ang = drift_per_day * day
        wd = math.cos(ang) * w + math.sin(ang) * turn
        X = rng.normal(size=(per_day, d))
        if jump_day is not None and day >= jump_day:
            X[: per_day // 2, 0] += 2.0
            wd = wd + np.r_[0.0, 0.8, np.zeros(d - 2)]
        y = ((X @ wd + 0.3 * rng.normal(size=per_day)) > 0).astype(int)
        out.append((X, y))
    return out


def _logreg():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=1000)


def evaluate_policy(stream, policy: str, window: int = 7, every: int = 1, warm: int = 7, seed: int = 0):
    """Accuracy on each day's data (predicted before its labels arrive) under a training policy:
    'static' trains once on the first `warm` days; 'stateless' retrains from scratch every `every` days on
    the last `window` days; 'stateful' updates an SGD model incrementally on each new day only.
    Returns (daily accuracies from day `warm` on, examples processed for training)."""
    from sklearn.linear_model import SGDClassifier
    Xw = np.vstack([x for x, _ in stream[:warm]])
    yw = np.concatenate([y for _, y in stream[:warm]])
    processed = len(yw)
    if policy == "stateful":
        model = SGDClassifier(loss="log_loss", alpha=1e-4, learning_rate="constant", eta0=0.05, random_state=seed)
        for _ in range(5):
            model.partial_fit(Xw, yw, classes=[0, 1])
        processed *= 5
    else:
        model = _logreg().fit(Xw, yw)
    accs = []
    for day in range(warm, len(stream)):
        X, y = stream[day]
        accs.append(float((model.predict(X) == y).mean()))
        if policy == "stateless" and (day + 1 - warm) % every == 0:
            lo = max(0, day + 1 - window)
            Xt = np.vstack([x for x, _ in stream[lo:day + 1]])
            yt = np.concatenate([yy for _, yy in stream[lo:day + 1]])
            model = _logreg().fit(Xt, yt)
            processed += len(yt)
        elif policy == "stateful":
            model.partial_fit(X, y)
            processed += len(y)
    return np.array(accs), processed


def staleness_curve(stream, lags, window: int = 7, test_days=range(30, 60)):
    """Mean accuracy on a test day of a model trained on the `window` days ending `lag` days earlier."""
    out = []
    for lag in lags:
        accs = []
        for t in test_days:
            hi = t - lag
            Xt = np.vstack([x for x, _ in stream[hi - window:hi]])
            yt = np.concatenate([y for _, y in stream[hi - window:hi]])
            X, y = stream[t]
            accs.append(float((_logreg().fit(Xt, yt).predict(X) == y).mean()))
        out.append((lag, float(np.mean(accs))))
    return out


# ---------------------------------------------------------------- canary
def canary_release(error_old: float, error_new: float, stages=(0.01, 0.05, 0.25, 0.5, 1.0),
                   requests_per_stage: int = 20000, max_ratio: float = 1.5, min_errors: int = 20, seed: int = 0):
    """Ramp traffic to a new model in stages. At each stage compare its error rate with the old model's on
    the same stage's traffic; roll back when the new rate exceeds max_ratio times the old one (once at least
    min_errors errors have been seen, to avoid deciding on noise). Returns the log and the outcome."""
    rng = np.random.default_rng(seed)
    log = []
    for share in stages:
        n_new = int(requests_per_stage * share)
        n_old = requests_per_stage - n_new
        e_new = int(rng.binomial(n_new, error_new))
        e_old = int(rng.binomial(max(n_old, 1), error_old))
        rate_new = e_new / max(n_new, 1)
        rate_old = e_old / max(n_old, 1) if n_old else error_old
        log.append((share, n_new, rate_new, rate_old))
        if e_new >= min_errors and rate_new > max_ratio * rate_old:
            return log, f"rolled back at {share:.0%}"
    return log, "fully released"


# ---------------------------------------------------------------- A/B testing
def two_proportion_z(conv_a: int, n_a: int, conv_b: int, n_b: int) -> tuple[float, float]:
    """z statistic and two-sided p-value for the difference of two conversion rates (pooled variance)."""
    pa, pb = conv_a / n_a, conv_b / n_b
    p = (conv_a + conv_b) / (n_a + n_b)
    se = math.sqrt(p * (1 - p) * (1 / n_a + 1 / n_b))
    z = (pb - pa) / se
    return z, math.erfc(abs(z) / math.sqrt(2))


def sample_size_per_arm(p_base: float, lift: float, alpha: float = 0.05, power: float = 0.8) -> int:
    """Users per arm to detect an absolute lift in a conversion rate with a two-sided test."""
    from scipy.stats import norm
    p1, p2 = p_base, p_base + lift
    za, zb = norm.ppf(1 - alpha / 2), norm.ppf(power)
    pbar = (p1 + p2) / 2
    num = (za * math.sqrt(2 * pbar * (1 - pbar)) + zb * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))) ** 2
    return math.ceil(num / lift ** 2)


def run_ab(p_a: float, p_b: float, n_per_arm: int, seed: int = 0):
    rng = np.random.default_rng(seed)
    ca, cb = int(rng.binomial(n_per_arm, p_a)), int(rng.binomial(n_per_arm, p_b))
    return ca, cb, two_proportion_z(ca, n_per_arm, cb, n_per_arm)


# ---------------------------------------------------------------- interleaving
def make_rankers(n_docs: int = 30, seed: int = 3):
    """True relevance per document, a current ranker A that orders documents by noisy relevance, and a
    candidate B that differs by one improvement: it swaps the weakest of A's top three results with the most
    relevant document from A's positions 4 to 10. A small change, like most real ranking launches."""
    rng = np.random.default_rng(seed)
    rel = rng.random(n_docs) ** 2
    a = np.argsort(-(rel + rng.normal(0, 0.4, n_docs)))
    b = a.copy()
    lo = int(np.argmin(rel[a[:3]]))
    hi = 3 + int(np.argmax(rel[a[3:10]]))
    b[lo], b[hi] = b[hi], b[lo]
    return rel, a, b


def click_model(ranking, rel, rng, k: int = 10, patience: float = 0.8, activity: float = 1.0):
    """Cascade-style user: scans the top k in order, clicks a document with probability
    1 - (1 - relevance)^activity, and stops scanning with probability 1 - patience after each result.
    `activity` varies between users: some click almost everything relevant, some almost nothing."""
    clicks = []
    for pos, d in enumerate(ranking[:k]):
        if rng.random() < 1 - (1 - rel[d]) ** activity:
            clicks.append(int(d))
        if rng.random() > patience:
            break
    return clicks


def draw_user(rng):
    """User heterogeneity: activity is log-normal, patience varies from impatient to thorough."""
    return {"activity": float(rng.lognormal(-0.5, 1.0)), "patience": float(rng.uniform(0.5, 0.95))}


def team_draft_interleave(a, b, rng, k: int = 10):
    """Team-draft interleaving: in each round a coin decides which ranker picks first; each picks its
    highest-ranked document not yet shown. Returns the merged list and which team each document came from."""
    shown, team = [], {}
    ia = ib = 0
    while len(shown) < k:
        order = ["A", "B"] if rng.random() < 0.5 else ["B", "A"]
        for t in order:
            src, idx = (a, ia) if t == "A" else (b, ib)
            while idx < len(src) and src[idx] in team:
                idx += 1
            if idx < len(src) and len(shown) < k:
                team[int(src[idx])] = t
                shown.append(int(src[idx]))
                idx += 1
            if t == "A":
                ia = idx
            else:
                ib = idx
    return shown, team


def sessions_to_decide(rel, a, b, method: str, n_sessions: int, seed: int = 0) -> bool:
    """Run n_sessions and return True if the experiment picks the truly better ranker (B) with a significant
    result (p < 0.05). A/B: half the users see each ranker, compare clicks per session (Welch test).
    Interleaving: every user sees the merged list, count sessions won by each team (sign test)."""
    from scipy.stats import binomtest, ttest_ind
    rng = np.random.default_rng(seed)
    if method == "ab":
        ca = [len(click_model(a, rel, rng, **draw_user(rng))) for _ in range(n_sessions // 2)]
        cb = [len(click_model(b, rel, rng, **draw_user(rng))) for _ in range(n_sessions // 2)]
        t, p = ttest_ind(cb, ca, equal_var=False)
        return bool(p < 0.05 and t > 0)
    wins_a = wins_b = 0
    for _ in range(n_sessions):
        shown, team = team_draft_interleave(a, b, rng)
        clicks = click_model(np.array(shown), rel, rng, **draw_user(rng))
        sa = sum(team[c] == "A" for c in clicks)
        sb = sum(team[c] == "B" for c in clicks)
        wins_a += sa > sb
        wins_b += sb > sa
    if wins_a + wins_b == 0:
        return False
    return bool(binomtest(wins_b, wins_a + wins_b, 0.5).pvalue < 0.05 and wins_b > wins_a)


# ---------------------------------------------------------------- bandits
def route_traffic(rates, n: int, method: str = "thompson", seed: int = 0):
    """Route n requests between model variants with unknown success rates: 'ab' splits evenly, 'thompson'
    samples each variant's Beta posterior and sends the request to the highest draw. Returns (successes,
    share of traffic per variant)."""
    rng = np.random.default_rng(seed)
    k = len(rates)
    s, f = np.ones(k), np.ones(k)
    pulls = np.zeros(k)
    total = 0
    for i in range(n):
        arm = i % k if method == "ab" else int(np.argmax(rng.beta(s, f)))
        r = rng.random() < rates[arm]
        s[arm] += r
        f[arm] += 1 - r
        pulls[arm] += 1
        total += r
    return int(total), pulls / n
