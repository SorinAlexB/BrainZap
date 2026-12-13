"""Near-duplicate detection with MinHash signatures and locality-sensitive hashing (chapter 12.24, Step 3)."""
from __future__ import annotations

import hashlib
import random
from collections import defaultdict
from itertools import combinations

PRIME = (1 << 61) - 1          # a Mersenne prime, the modulus of the hash family


def shingles(text: str, k: int = 3) -> set[str]:
    """The set of word k-grams of a text, lowercased."""
    w = text.lower().split()
    if len(w) < k:
        return {" ".join(w)} if w else set()
    return {" ".join(w[i:i + k]) for i in range(len(w) - k + 1)}


def jaccard(a: set, b: set) -> float:
    return len(a & b) / len(a | b) if a | b else 1.0


def stable_hash(s: str) -> int:
    """A 61-bit hash of a string that does not change between runs (Python's own hash() is salted per process)."""
    return int.from_bytes(hashlib.blake2b(s.encode(), digest_size=8).digest(), "big") % PRIME


class MinHasher:
    """n_hashes random permutations simulated by h_i(x) = (a_i x + b_i) mod p. The signature of a set is the minimum
    of every h_i over its elements; two sets agree at position i with probability equal to their Jaccard similarity."""

    def __init__(self, n_hashes: int = 128, seed: int = 0) -> None:
        rng = random.Random(seed)
        self.a = [rng.randrange(1, PRIME) for _ in range(n_hashes)]
        self.b = [rng.randrange(0, PRIME) for _ in range(n_hashes)]
        self.n = n_hashes

    def signature(self, items: set[str]) -> tuple[int, ...]:
        xs = [stable_hash(s) for s in items]
        return tuple(min((a * x + b) % PRIME for x in xs) for a, b in zip(self.a, self.b))


def estimate_jaccard(sig_a: tuple[int, ...], sig_b: tuple[int, ...]) -> float:
    """Share of signature positions on which the two signatures agree."""
    return sum(x == y for x, y in zip(sig_a, sig_b)) / len(sig_a)


def lsh_match_probability(s: float, bands: int, rows: int) -> float:
    """Probability that two sets of Jaccard similarity s share at least one band: 1 - (1 - s^r)^b."""
    return 1.0 - (1.0 - s ** rows) ** bands


def lsh_threshold(bands: int, rows: int) -> float:
    """The similarity at which the S-curve is steepest, approximately (1 / b)^(1 / r)."""
    return (1.0 / bands) ** (1.0 / rows)


def lsh_candidates(signatures: dict[int, tuple[int, ...]], bands: int, rows: int) -> set[tuple[int, int]]:
    """Pairs of document ids whose signatures are equal on all `rows` positions of at least one of the `bands` bands."""
    n = len(next(iter(signatures.values())))
    assert bands * rows <= n, "bands * rows must not exceed the signature length"
    pairs: set[tuple[int, int]] = set()
    for band in range(bands):
        buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
        for doc, sig in signatures.items():
            buckets[sig[band * rows:(band + 1) * rows]].append(doc)
        for docs in buckets.values():
            pairs.update(combinations(sorted(docs), 2))
    return pairs


VOCAB_TOPICS = {t: [f"{t}{i}" for i in range(60)] for t in ("alpha", "beta", "gamma", "delta")}


def make_corpus(n_docs: int = 120, n_planted: int = 15, change: float = 0.04, seed: int = 0, length: int = 70
                ) -> tuple[dict[int, str], set[tuple[int, int]]]:
    """Random word-salad documents plus `n_planted` near-duplicates: a copy of an earlier document in which a share
    `change` of the words is replaced by a random word. Returns the documents and the planted (original, copy) pairs."""
    rng = random.Random(seed)
    docs: dict[int, str] = {}
    for i in range(n_docs):
        topic = rng.choice(sorted(VOCAB_TOPICS))
        words = [rng.choice(VOCAB_TOPICS[topic]) if rng.random() < 0.7 else f"common{rng.randrange(40)}" for _ in range(length)]
        docs[i] = " ".join(words)
    planted = set()
    for j in range(n_planted):
        src = rng.randrange(n_docs)
        words = docs[src].split()
        for pos in range(len(words)):
            if rng.random() < change:
                words[pos] = f"edit{rng.randrange(1000)}"
        new_id = n_docs + j
        docs[new_id] = " ".join(words)
        planted.add((src, new_id))
    return docs, planted


def dedup(docs: dict[int, str], threshold: float = 0.5, bands: int = 32, rows: int = 4, n_hashes: int = 128,
          k: int = 3) -> tuple[dict[int, str], list[tuple[int, int, float]]]:
    """Keep the first of every group of near-duplicates. Candidate pairs from LSH are verified with the estimated
    Jaccard from the signatures; returns the surviving documents and the removed (kept, removed, similarity) triples."""
    hasher = MinHasher(n_hashes)
    sets = {i: shingles(t, k) for i, t in docs.items()}
    sigs = {i: hasher.signature(s) for i, s in sets.items()}
    removed: dict[int, tuple[int, float]] = {}
    for a, b in sorted(lsh_candidates(sigs, bands, rows)):
        if b in removed or a in removed:
            continue
        sim = estimate_jaccard(sigs[a], sigs[b])
        if sim >= threshold:
            removed[b] = (a, sim)
    kept = {i: t for i, t in docs.items() if i not in removed}
    return kept, [(a, b, s) for b, (a, s) in sorted(removed.items())]


def intra_document_repeat(text: str, k: int = 3) -> float:
    """Share of a document's word k-grams that are repeats of an earlier k-gram of the same document."""
    w = text.lower().split()
    grams = [" ".join(w[i:i + k]) for i in range(max(len(w) - k + 1, 0))]
    return 1.0 - len(set(grams)) / len(grams) if grams else 0.0
