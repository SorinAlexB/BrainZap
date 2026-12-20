"""Text summarisation from scratch: synthetic news articles with reference summaries, ROUGE-1, ROUGE-2 and
ROUGE-L, the lead baseline and why it is strong, TF-IDF centroid and TextRank extractive summarisers,
maximal marginal relevance against redundancy, a supervised sentence scorer, a factual-consistency check
that ROUGE misses, and map-reduce summarisation of long documents. Chapter 10.17."""
from __future__ import annotations

import math
import random
import re
from collections import Counter

import numpy as np

COMPANIES = ["norvik", "altamesa", "brightwell", "corvane", "duskfield", "elmora", "fenwright", "galloway",
             "harrowgate", "ironvale", "jessamine", "kestrel"]
CITIES = ["lisbon", "oslo", "lyon", "porto", "krakow", "leeds", "graz", "turin", "malmo", "ghent"]
PEOPLE = ["maria lind", "tomas berg", "ana costa", "james okafor", "lena fischer", "omar haddad",
          "sofia rossi", "jan novak", "aiko tanaka", "pedro silva"]
PRODUCTS = ["battery", "drone", "vaccine", "satellite", "chip", "turbine", "robot", "scanner"]
EVENT_TYPES = ["acquisition", "factory", "recall", "launch"]


def make_article(rng: random.Random, shuffle: bool = False):
    """A news-style article and its reference summary. Each article reports one event with key facts
    (company, city, number, person, product); the reference states the key facts in two sentences. The
    article has a lead sentence, details, a quote, background unrelated to the event, and a sentence that
    repeats the lead in other words."""
    c, c2 = rng.sample(COMPANIES, 2)
    city, person, prod = rng.choice(CITIES), rng.choice(PEOPLE), rng.choice(PRODUCTS)
    n = rng.choice([120, 250, 400, 800, 1500, 3000])
    money = rng.choice([2, 5, 12, 40, 90])
    kind = rng.choice(EVENT_TYPES)
    if kind == "acquisition":
        lead = f"{c} agreed to buy {c2} for {money} million euros on monday ."
        detail = [f"the deal gives {c} control of the {prod} plant that {c2} runs in {city} .",
                  f"about {n} workers at the {city} plant will keep their jobs , the companies said .",
                  f"regulators must still approve the purchase , which is expected to close next year ."]
        repeat = f"the takeover of {c2} by {c} is valued at {money} million euros ."
        ref = [f"{c} will buy {c2} for {money} million euros .",
               f"the deal includes the {city} {prod} plant and its {n} workers ."]
    elif kind == "factory":
        lead = f"{c} will open a new {prod} factory in {city} , creating {n} jobs ."
        detail = [f"the company will invest {money} million euros in the site over three years .",
                  f"production of the {prod} is planned to start in the spring .",
                  f"local officials in {city} welcomed the decision ."]
        repeat = f"the {city} plant will employ {n} people making the {prod} , {c} said ."
        ref = [f"{c} will open a {prod} factory in {city} with {n} jobs .",
               f"it will invest {money} million euros over three years ."]
    elif kind == "recall":
        lead = f"{c} is recalling {n} units of its {prod} after reports of overheating ."
        detail = [f"the fault was first found by engineers in {city} last month .",
                  f"customers can return the {prod} for a full refund , the company said .",
                  f"the recall is expected to cost about {money} million euros ."]
        repeat = f"overheating has forced {c} to take back {n} of its {prod} units ."
        ref = [f"{c} is recalling {n} {prod} units because they overheat .",
               f"the recall will cost about {money} million euros ."]
    else:
        lead = f"{c} launched a new {prod} in {city} on tuesday , priced at {money} hundred euros ."
        detail = [f"the company hopes to sell {n} units in the first month .",
                  f"the {prod} was designed by a team in {city} over four years .",
                  f"early reviews praised its battery life and low weight ."]
        repeat = f"{c} has introduced its new {prod} at a price of {money} hundred euros ."
        ref = [f"{c} launched a {prod} in {city} for {money} hundred euros .",
               f"it hopes to sell {n} units in the first month ."]
    quote = f"\" this is an important day for us , \" said {person} , chief executive of {c} ."
    background = [f"{c} was founded more than {rng.choice([20, 35, 60])} years ago .",
                  f"shares of {c} rose {rng.choice([1, 2, 3, 4])} percent in early trading .",
                  f"the weather in {rng.choice(CITIES)} was mild for the season ."]
    body = detail[:2] + [quote, repeat] + detail[2:] + background
    rng.shuffle(body)
    sents = [lead] + body
    if shuffle:
        rng.shuffle(sents)
    facts = {"company": c, "city": city, "number": str(n), "money": str(money), "product": prod}
    return {"sentences": sents, "reference": ref, "facts": facts, "kind": kind}


def make_corpus(n: int, seed: int = 0, shuffle: bool = False):
    rng = random.Random(seed)
    return [make_article(rng, shuffle) for _ in range(n)]


def tokens(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


# ---------------------------------------------------------------- ROUGE
def _ngrams(t: list[str], n: int) -> Counter:
    return Counter(tuple(t[i:i + n]) for i in range(len(t) - n + 1))


def rouge_n(summary: str, reference: str, n: int = 1) -> dict[str, float]:
    """Lin 2004: n-gram overlap between summary and reference, as recall, precision and F1."""
    s, r = _ngrams(tokens(summary), n), _ngrams(tokens(reference), n)
    overlap = sum((s & r).values())
    rec = overlap / max(sum(r.values()), 1)
    prec = overlap / max(sum(s.values()), 1)
    f = 0.0 if overlap == 0 else 2 * prec * rec / (prec + rec)
    return {"r": rec, "p": prec, "f": f}


def lcs_length(a: list[str], b: list[str]) -> int:
    """Longest common subsequence by dynamic programming."""
    dp = [[0] * (len(b) + 1) for _ in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            dp[i][j] = dp[i - 1][j - 1] + 1 if a[i - 1] == b[j - 1] else max(dp[i - 1][j], dp[i][j - 1])
    return dp[-1][-1]


def rouge_l(summary: str, reference: str) -> dict[str, float]:
    """ROUGE-L: precision and recall from the longest common subsequence, rewarding words in the same order
    without requiring them to be adjacent."""
    s, r = tokens(summary), tokens(reference)
    l = lcs_length(s, r)
    rec, prec = l / max(len(r), 1), l / max(len(s), 1)
    return {"r": rec, "p": prec, "f": 0.0 if l == 0 else 2 * prec * rec / (prec + rec)}


def rouge_all(summary: str, reference: str) -> tuple[float, float, float]:
    """ROUGE-1, ROUGE-2 and ROUGE-L F1, x 100."""
    return (100 * rouge_n(summary, reference, 1)["f"], 100 * rouge_n(summary, reference, 2)["f"],
            100 * rouge_l(summary, reference)["f"])


def evaluate(summarise, articles, k: int = 2) -> np.ndarray:
    """Mean ROUGE-1/2/L F1 of `summarise(article_sentences, k) -> list of sentence indices`."""
    scores = []
    for a in articles:
        idx = summarise(a["sentences"], k)
        scores.append(rouge_all(" ".join(a["sentences"][i] for i in sorted(idx)), " ".join(a["reference"])))
    return np.mean(scores, axis=0)


# ---------------------------------------------------------------- extractive summarisers
def lead(sents: list[str], k: int) -> list[int]:
    return list(range(min(k, len(sents))))


def random_k(sents: list[str], k: int, seed: int = 0) -> list[int]:
    return random.Random(seed + len(sents)).sample(range(len(sents)), k)


def tfidf_matrix(sents: list[str], idf: dict[str, float] | None = None) -> np.ndarray:
    """Rows: L2-normalised TF-IDF vectors of the sentences (idf from the article itself if not given)."""
    toks = [tokens(s) for s in sents]
    vocab = sorted({t for ts in toks for t in ts})
    index = {t: i for i, t in enumerate(vocab)}
    if idf is None:
        df = Counter(t for ts in toks for t in set(ts))
        idf = {t: math.log((1 + len(sents)) / (1 + df[t])) + 1 for t in vocab}
    M = np.zeros((len(sents), len(vocab)))
    for i, ts in enumerate(toks):
        for t, c in Counter(ts).items():
            M[i, index[t]] = c * idf.get(t, 1.0)
    norms = np.linalg.norm(M, axis=1, keepdims=True)
    return M / np.where(norms == 0, 1, norms)


def centroid(sents: list[str], k: int) -> list[int]:
    """Radev et al.: pick the sentences most similar to the document's mean TF-IDF vector."""
    M = tfidf_matrix(sents)
    c = M.mean(0)
    return list(np.argsort(-(M @ c), kind="stable")[:k])


def pagerank(W: np.ndarray, d: float = 0.85, iters: int = 100) -> np.ndarray:
    """Power iteration on a weighted graph: r = (1 - d) / n + d * W_norm^T r, rows of W normalised."""
    n = len(W)
    rows = W.sum(1, keepdims=True)
    P = np.where(rows > 0, W / np.where(rows == 0, 1, rows), 1.0 / n)
    r = np.full(n, 1.0 / n)
    for _ in range(iters):
        r = (1 - d) / n + d * P.T @ r
    return r


def textrank(sents: list[str], k: int) -> list[int]:
    """Mihalcea and Tarau: build a graph whose edge weights are sentence similarities and rank sentences by
    PageRank: a sentence is central if it is similar to many central sentences."""
    M = tfidf_matrix(sents)
    W = M @ M.T
    np.fill_diagonal(W, 0)
    return list(np.argsort(-pagerank(W), kind="stable")[:k])


def mmr(sents: list[str], k: int, lam: float = 0.6, relevance=None) -> list[int]:
    """Maximal marginal relevance (Carbonell and Goldstein): repeatedly add the sentence maximising
    lam * relevance - (1 - lam) * max similarity to the sentences already chosen."""
    M = tfidf_matrix(sents)
    rel = M @ M.mean(0) if relevance is None else np.asarray(relevance, dtype=float)
    chosen: list[int] = []
    while len(chosen) < min(k, len(sents)):
        best, arg = -np.inf, None
        for i in range(len(sents)):
            if i in chosen:
                continue
            red = max((M[i] @ M[j] for j in chosen), default=0.0)
            v = lam * rel[i] - (1 - lam) * red
            if v > best:
                best, arg = v, i
        chosen.append(arg)
    return chosen


def redundancy(sents: list[str], idx: list[int]) -> float:
    """Mean pairwise TF-IDF cosine similarity among the chosen sentences."""
    M = tfidf_matrix(sents)
    pairs = [(a, b) for i, a in enumerate(idx) for b in idx[i + 1:]]
    return float(np.mean([M[a] @ M[b] for a, b in pairs])) if pairs else 0.0


# ---------------------------------------------------------------- supervised extraction
def oracle_labels(article, k: int = 2) -> list[int]:
    """Greedy oracle (Nallapati et al.): add the sentence that most increases ROUGE-1 + ROUGE-2 with the
    reference, k times. These labels train a supervised extractor."""
    ref = " ".join(article["reference"])
    chosen: list[int] = []
    for _ in range(k):
        best, arg = -1.0, None
        for i in range(len(article["sentences"])):
            if i in chosen:
                continue
            text = " ".join(article["sentences"][j] for j in sorted(chosen + [i]))
            r1, r2, _ = rouge_all(text, ref)
            if r1 + r2 > best:
                best, arg = r1 + r2, i
        chosen.append(arg)
    return chosen


def sentence_features(sents: list[str]) -> list[dict]:
    """Position, length, centrality and a few lexical cues for each sentence."""
    M = tfidf_matrix(sents)
    cent = M @ M.mean(0)
    feats = []
    for i, s in enumerate(sents):
        t = tokens(s)
        f = {"pos=" + str(min(i, 5)): 1, "len": len(t) / 20, "cent": float(cent[i]),
             "has_number": float(any(w.isdigit() for w in t)), "quote": float('"' in s)}
        for w in set(t):
            if not w.isdigit():
                f["w=" + w] = 1
        feats.append(f)
    return feats


class SupervisedExtractor:
    """Logistic regression on sentence features, trained on oracle labels; picks the k highest-scoring
    sentences."""

    def fit(self, articles, k: int = 2):
        from sklearn.feature_extraction import DictVectorizer
        from sklearn.linear_model import LogisticRegression
        X, y = [], []
        for a in articles:
            lab = set(oracle_labels(a, k))
            for i, f in enumerate(sentence_features(a["sentences"])):
                X.append(f)
                y.append(int(i in lab))
        self.vec = DictVectorizer()
        self.clf = LogisticRegression(C=1.0, max_iter=2000).fit(self.vec.fit_transform(X), y)
        return self

    def __call__(self, sents, k):
        p = self.clf.predict_proba(self.vec.transform(sentence_features(sents)))[:, 1]
        return list(np.argsort(-p, kind="stable")[:k])


# ---------------------------------------------------------------- factual consistency
FACT_WORDS = set(COMPANIES) | set(CITIES) | set(PRODUCTS)


def fact_tokens(text: str) -> set[str]:
    """Named things and numbers: the tokens whose errors change what a summary claims."""
    return {t for t in tokens(text) if t in FACT_WORDS or t.isdigit()}


def unsupported_facts(summary: str, source: str) -> set[str]:
    """Facts (names, numbers) stated in the summary that do not appear in the source: a simple, strict
    check for one kind of hallucination."""
    return fact_tokens(summary) - fact_tokens(source)


def fact_precision(summary: str, source: str) -> float:
    f = fact_tokens(summary)
    return 1.0 if not f else 1 - len(f - fact_tokens(source)) / len(f)


# ---------------------------------------------------------------- long documents
def map_reduce(sents: list[str], k: int, chunk: int = 8, per_chunk: int = 2, summarise=centroid) -> list[int]:
    """Summarise each chunk of `chunk` sentences to `per_chunk` sentences, then summarise the concatenation
    of the chunk summaries to k sentences. Returns indices into the original sentences."""
    picked = []
    for start in range(0, len(sents), chunk):
        part = sents[start:start + chunk]
        picked += [start + i for i in summarise(part, min(per_chunk, len(part)))]
    final = summarise([sents[i] for i in picked], k)
    return [picked[i] for i in final]
