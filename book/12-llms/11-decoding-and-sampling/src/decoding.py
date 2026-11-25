"""Decoding strategies for language models (chapter 12.11).

Every function works on one vector of next-token logits (a 1-D NumPy array)
or on a `step_fn(prefix) -> log-probabilities` callback, so the same code
drives a toy table or a trained GPT.
"""
from __future__ import annotations

from collections import Counter
from typing import Callable, Sequence

import numpy as np

NEG_INF = -np.inf
StepFn = Callable[[Sequence[int]], np.ndarray]


def softmax(logits: np.ndarray, temperature: float = 1.0) -> np.ndarray:
    """Probabilities softmax(logits / temperature). -inf logits get probability 0."""
    if temperature <= 0:
        raise ValueError("temperature must be > 0; use greedy decoding for T -> 0")
    z = np.asarray(logits, dtype=np.float64) / temperature
    z = z - np.max(z)
    e = np.exp(z)
    return e / e.sum()


def top_k_filter(logits: np.ndarray, k: int) -> np.ndarray:
    """Keep the k largest logits (ties broken by lower index), set the rest to -inf."""
    logits = np.asarray(logits, dtype=np.float64)
    if not 1 <= k <= len(logits):
        raise ValueError("need 1 <= k <= vocabulary size")
    keep = np.argsort(-logits, kind="stable")[:k]
    out = np.full_like(logits, NEG_INF)
    out[keep] = logits[keep]
    return out


def top_p_filter(logits: np.ndarray, p: float) -> np.ndarray:
    """Nucleus filter: keep the smallest set of most likely tokens whose mass is >= p.

    A token survives if the probability mass of the tokens ranked above it is < p,
    so the most likely token always survives.
    """
    if not 0 < p <= 1:
        raise ValueError("need 0 < p <= 1")
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax(logits)
    order = np.argsort(-probs, kind="stable")
    mass_before = np.cumsum(probs[order]) - probs[order]
    keep = order[mass_before < p]
    out = np.full_like(logits, NEG_INF)
    out[keep] = logits[keep]
    return out


def min_p_filter(logits: np.ndarray, p_base: float) -> np.ndarray:
    """Min-p filter: keep tokens whose probability is >= p_base * (largest probability)."""
    if not 0 <= p_base <= 1:
        raise ValueError("need 0 <= p_base <= 1")
    logits = np.asarray(logits, dtype=np.float64)
    probs = softmax(logits)
    out = np.where(probs >= p_base * probs.max(), logits, NEG_INF)
    return out


def repetition_penalty(logits: np.ndarray, previous: Sequence[int], penalty: float) -> np.ndarray:
    """CTRL-style penalty as implemented in Hugging Face transformers.

    For every token id already in `previous`, a positive logit is divided by
    `penalty` and a negative logit is multiplied by it, so penalty > 1 always
    lowers that token's probability. Each id is penalised once, however often it
    occurred.
    """
    out = np.asarray(logits, dtype=np.float64).copy()
    for t in set(previous):
        out[t] = out[t] / penalty if out[t] > 0 else out[t] * penalty
    return out


def frequency_presence_penalty(logits: np.ndarray, previous: Sequence[int],
                               frequency: float = 0.0, presence: float = 0.0) -> np.ndarray:
    """Additive penalties: logit[j] -= frequency * count[j] + presence * (count[j] > 0)."""
    out = np.asarray(logits, dtype=np.float64).copy()
    for t, c in Counter(previous).items():
        out[t] -= frequency * c + presence
    return out


def sample(probs: np.ndarray, rng: np.random.Generator) -> int:
    """Draw one token id from a probability vector."""
    return int(rng.choice(len(probs), p=probs))


def sample_next(logits: np.ndarray, rng: np.random.Generator, temperature: float = 1.0,
                top_k: int | None = None, top_p: float | None = None,
                min_p: float | None = None) -> int:
    """Temperature first, then the filters, then renormalise and sample.

    Temperature is applied before top-p and min-p because it changes the
    probabilities those filters look at (the order used by Hugging Face).
    """
    z = np.asarray(logits, dtype=np.float64) / temperature
    if top_k is not None:
        z = top_k_filter(z, top_k)
    if top_p is not None:
        z = top_p_filter(z, top_p)
    if min_p is not None:
        z = min_p_filter(z, min_p)
    return sample(softmax(z), rng)


def greedy_decode(step_fn: StepFn, prefix: Sequence[int], n_new: int) -> list[int]:
    """Append the arg-max token n_new times."""
    seq = list(prefix)
    for _ in range(n_new):
        seq.append(int(np.argmax(step_fn(seq))))
    return seq


def beam_search(step_fn: StepFn, prefix: Sequence[int], n_new: int, beam_width: int,
                eos: int | None = None, length_alpha: float = 0.0) -> tuple[list[int], float]:
    """Keep the beam_width highest-scoring partial sequences at every step.

    Score = sum of token log-probabilities of the generated part, divided by
    (generated length) ** length_alpha. A hypothesis that emits `eos` is
    finished and stops growing. Returns (best sequence, its score).
    """
    start = len(prefix)
    beams: list[tuple[float, list[int]]] = [(0.0, list(prefix))]
    finished: list[tuple[float, list[int]]] = []

    def norm(lp: float, seq: list[int]) -> float:
        return lp / (len(seq) - start) ** length_alpha

    for _ in range(n_new):
        candidates = []
        for lp, seq in beams:
            logp = np.asarray(step_fn(seq), dtype=np.float64)
            for t in np.argsort(-logp, kind="stable")[:beam_width]:
                candidates.append((lp + float(logp[t]), seq + [int(t)]))
        candidates.sort(key=lambda c: -c[0])
        beams = []
        for lp, seq in candidates:
            if eos is not None and seq[-1] == eos:
                finished.append((lp, seq))
            else:
                beams.append((lp, seq))
            if len(beams) == beam_width:
                break
        if not beams:
            break
    pool = finished + beams
    best_lp, best_seq = max(pool, key=lambda c: norm(c[0], c[1]))
    return best_seq, norm(best_lp, best_seq)


def sequence_logprob(step_fn: StepFn, prefix: Sequence[int], continuation: Sequence[int]) -> float:
    """Total log-probability of `continuation` after `prefix`."""
    seq, total = list(prefix), 0.0
    for t in continuation:
        total += float(step_fn(seq)[t])
        seq.append(t)
    return total
