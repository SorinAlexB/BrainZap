"""Reference solutions for the chapter 12.11 exercises.

Exercise 1 (by hand). Probabilities [0.4, 0.3, 0.2, 0.1].
(a) top-p with p = 0.75: 0.4 < 0.75, 0.7 < 0.75, 0.9 >= 0.75, so three tokens
    survive with renormalised probabilities 0.4/0.9, 0.3/0.9, 0.2/0.9
    = 0.444, 0.333, 0.222.
(b) top-k with k = 2: 0.4/0.7 = 0.571 and 0.3/0.7 = 0.429.
(c) min-p with p_base = 0.5: threshold 0.5 * 0.4 = 0.2, so the first three
    tokens survive, the same set as (a).
(d) As T -> 0 every ratio P_T(i) / P_T(top) = exp((z_i - z_top) / T) -> 0 for
    i below the top, so the distribution becomes one-hot on the arg-max:
    greedy decoding. As T -> infinity every z_i / T -> 0 and the distribution
    becomes uniform.
"""
from __future__ import annotations

import itertools
from typing import Callable, Sequence

import numpy as np

from decoding import softmax


def epsilon_filter(logits: np.ndarray, eps: float) -> np.ndarray:
    """Exercise 2. Keep tokens with probability > eps; always keep the top token."""
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax(logits)
    keep = probs > eps
    keep[int(np.argmax(probs))] = True
    return np.where(keep, logits, -np.inf)


def entropy_at_temperature(logits: np.ndarray, temperature: float) -> float:
    """Exercise 3. Shannon entropy (nats) of softmax(logits / T)."""
    p = softmax(logits, temperature)
    p = p[p > 0]
    return float(-(p * np.log(p)).sum())


def exhaustive_best(step_fn: Callable[[Sequence[int]], np.ndarray], prefix: Sequence[int],
                    n_new: int, vocab_size: int) -> tuple[list[int], float]:
    """Exercise 4. Score every continuation of length n_new; return the most probable.

    Cost is vocab_size ** n_new model calls per position, which is why nobody
    decodes this way beyond toy sizes.
    """
    best, best_lp = None, -np.inf
    for cont in itertools.product(range(vocab_size), repeat=n_new):
        seq, lp = list(prefix), 0.0
        for t in cont:
            lp += float(step_fn(seq)[t])
            seq.append(t)
            if lp == -np.inf:
                break
        if lp > best_lp:
            best, best_lp = seq, lp
    return best, best_lp


def no_repeat_ngram_filter(logits: np.ndarray, seq: Sequence[int], n: int) -> np.ndarray:
    """Exercise 5. Ban every token that would complete an n-gram already present in seq.

    Same rule as `no_repeat_ngram_size` in Hugging Face transformers. It is
    harmful for code because correct programs repeat n-grams constantly
    (`self.`, `) {`, a variable name followed by the same operator).
    """
    out = np.asarray(logits, dtype=np.float64).copy()
    seq = list(seq)
    if n < 1 or len(seq) < n - 1:
        return out
    current = tuple(seq[len(seq) - (n - 1):]) if n > 1 else ()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == current:
            out[seq[i + n - 1]] = -np.inf
    return out
