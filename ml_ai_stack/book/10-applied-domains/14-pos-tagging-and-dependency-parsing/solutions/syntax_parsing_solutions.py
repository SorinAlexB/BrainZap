"""Solutions to the exercises of chapter 10.14."""
from __future__ import annotations

from collections import Counter, defaultdict

import numpy as np


class SuffixTagger:
    """Most-frequent tag for known words; for unknown words, the most frequent tag of the longest suffix
    (up to max_len letters) seen in training. This alone fixes most unknown-word errors of the baseline."""

    def __init__(self, max_len: int = 4):
        self.max_len = max_len

    def fit(self, sents):
        words, sufs, allc = defaultdict(Counter), defaultdict(Counter), Counter()
        for ws, ts, *_ in sents:
            for w, t in zip(ws, ts):
                words[w][t] += 1
                allc[t] += 1
                for k in range(1, self.max_len + 1):
                    if len(w) > k:
                        sufs[w[-k:]][t] += 1
        self.words = {w: c.most_common(1)[0][0] for w, c in words.items()}
        self.sufs = {s: c.most_common(1)[0][0] for s, c in sufs.items()}
        self.default = allc.most_common(1)[0][0]
        return self

    def tag(self, ws):
        out = []
        for w in ws:
            if w in self.words:
                out.append(self.words[w])
                continue
            for k in range(self.max_len, 0, -1):
                if w[-k:] in self.sufs:
                    out.append(self.sufs[w[-k:]])
                    break
            else:
                out.append(self.default)
        return out


def accuracy_by_label(pred_heads, gold_heads, gold_labels) -> dict[str, float]:
    """Head accuracy for each gold label: shows which relations a parser finds hard."""
    ok, tot = Counter(), Counter()
    for ph, gh, gl in zip(pred_heads, gold_heads, gold_labels):
        for p, g, l in zip(ph, gh, gl):
            tot[l] += 1
            ok[l] += p == g
    return {l: ok[l] / tot[l] for l in sorted(tot)}


def tree_from_transitions(actions: list[tuple[str, str | None]], n: int):
    """Replay arc-standard actions on a sentence of n words and return (heads, labels)."""
    stack, buffer = [0], list(range(1, n + 1))
    heads, labels = [None] * n, [None] * n
    for a, lab in actions:
        if a == "SHIFT":
            stack.append(buffer.pop(0))
        elif a == "LEFT":
            d = stack.pop(-2)
            heads[d - 1], labels[d - 1] = stack[-1], lab
        else:
            d = stack.pop()
            heads[d - 1], labels[d - 1] = stack[-1], lab
    return heads, labels


def eisner(scores: np.ndarray) -> list[int]:
    """Best projective tree in O(n^3). scores[h, d] for nodes 0..n (0 = ROOT). Complete spans C[s][t][dir]
    and incomplete spans I[s][t][dir] (dir 1: head on the left, 0: head on the right), with back-pointers."""
    N = scores.shape[0]
    NEG = -np.inf
    C = np.full((N, N, 2), NEG)
    I = np.full((N, N, 2), NEG)
    Cb = np.zeros((N, N, 2), dtype=int)
    Ib = np.zeros((N, N, 2), dtype=int)
    for s in range(N):
        C[s, s, 0] = C[s, s, 1] = 0.0
    for k in range(1, N):
        for s in range(N - k):
            t = s + k
            vals = [C[s, r, 1] + C[r + 1, t, 0] for r in range(s, t)]
            r = int(np.argmax(vals))
            I[s, t, 0] = vals[r] + scores[t, s]
            I[s, t, 1] = vals[r] + scores[s, t]
            Ib[s, t, 0] = Ib[s, t, 1] = s + r
            vals0 = [C[s, r, 0] + I[r, t, 0] for r in range(s, t)]
            r0 = int(np.argmax(vals0))
            C[s, t, 0], Cb[s, t, 0] = vals0[r0], s + r0
            vals1 = [I[s, r, 1] + C[r, t, 1] for r in range(s + 1, t + 1)]
            r1 = int(np.argmax(vals1))
            C[s, t, 1], Cb[s, t, 1] = vals1[r1], s + 1 + r1
    heads = [0] * N

    def complete(s, t, d):
        if s == t:
            return
        r = Cb[s, t, d]
        if d == 0:
            complete(s, r, 0)
            incomplete(r, t, 0)
        else:
            incomplete(s, r, 1)
            complete(r, t, 1)

    def incomplete(s, t, d):
        r = Ib[s, t, d]
        if d == 0:
            heads[s] = t
        else:
            heads[t] = s
        complete(s, r, 1)
        complete(r + 1, t, 0)

    complete(0, N - 1, 1)
    return heads[1:]


def dependency_path(heads: list[int], i: int, j: int) -> list[int]:
    """The path of words from i to j through the tree (1-based, ROOT = 0): up from i to the lowest common
    ancestor, then down to j. Relation extraction uses the words on this path as features."""
    def up(x):
        path = [x]
        while x != 0:
            x = heads[x - 1]
            path.append(x)
        return path
    a, b = up(i), up(j)
    common = next(x for x in a if x in b)
    return a[:a.index(common) + 1] + b[:b.index(common)][::-1]
