"""Reference solutions for the chapter 14.1 exercises.

Exercise 1 (spot the leak).
- The model is built before `torch.manual_seed(0)`, so its initial weights come
  from an unseeded generator. Fix: seed first, then build the model.
- The DataLoader has no explicit generator; the shuffle then uses the global torch
  generator, which is seeded but consumed by everything before it. Fix: pass
  `generator=torch.Generator().manual_seed(seed)`.
- The four workers apply `random` crops. Each worker is a separate process whose
  `random` module is not seeded by the main process. Fix: a `worker_init_fn` that
  seeds `random` and NumPy from `torch.initial_seed()`.
- `list(set(tokens))` depends on PYTHONHASHSEED, so token ids change per process.
  Fix: `sorted(set(tokens))`.
- On a GPU, nondeterministic kernels remain. Fix: `torch.use_deterministic_algorithms(True)`,
  `torch.backends.cudnn.benchmark = False`, `CUBLAS_WORKSPACE_CONFIG=:4096:8`.
"""
from __future__ import annotations

import hashlib
import math
import random
from collections import Counter
from typing import Callable, Hashable, Sequence, TypeVar

T = TypeVar("T")


def seeded_shuffle(items: Sequence[T], seed: int) -> list[T]:
    """Return a shuffled copy using a private generator; global `random` is untouched."""
    out = list(items)
    random.Random(seed).shuffle(out)
    return out


def build_vocab(texts: Sequence[str], min_count: int = 1) -> dict[str, int]:
    """Token -> id, most frequent first, ties alphabetical. Independent of hash seeds."""
    counts = Counter(tok for t in texts for tok in t.split())
    kept = [(tok, c) for tok, c in counts.items() if c >= min_count]
    kept.sort(key=lambda tc: (-tc[1], tc[0]))
    return {tok: i for i, (tok, _) in enumerate(kept)}


def welch_t(a: Sequence[float], b: Sequence[float]) -> tuple[float, float]:
    """Welch's t statistic for mean(b) - mean(a) and its Welch-Satterthwaite degrees of freedom."""
    if len(a) < 2 or len(b) < 2:
        raise ValueError("need at least two scores per group")
    ma, mb = sum(a) / len(a), sum(b) / len(b)
    va = sum((x - ma) ** 2 for x in a) / (len(a) - 1)
    vb = sum((x - mb) ** 2 for x in b) / (len(b) - 1)
    sa, sb = va / len(a), vb / len(b)
    t = (mb - ma) / math.sqrt(sa + sb)
    df = (sa + sb) ** 2 / (sa ** 2 / (len(a) - 1) + sb ** 2 / (len(b) - 1))
    return t, df


def seed_verdict(a: Sequence[float], b: Sequence[float], threshold: float = 2.0) -> str:
    """Compare per-seed scores of two configurations with a Welch t threshold."""
    t, _ = welch_t(a, b)
    if t > threshold:
        return "b better"
    if t < -threshold:
        return "a better"
    return "no clear difference"


def group_split(rows: Sequence[T], group_of: Callable[[T], Hashable],
                test_fraction: float = 0.2) -> tuple[list[T], list[T]]:
    """Split rows by hashing their group key, so groups never straddle the split.

    Hashing the row index would put different rows of one patient on both sides:
    the model would be tested on a patient it has already seen, and the test score
    would overstate how well it works on new patients. The index also changes when
    rows are inserted or reordered, so rows would move between splits.
    """
    train, test = [], []
    for r in rows:
        digest = hashlib.sha256(str(group_of(r)).encode("utf-8")).digest()
        u = int.from_bytes(digest[:8], "big") / 2**64
        (test if u < test_fraction else train).append(r)
    return train, test
