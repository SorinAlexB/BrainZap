"""Reference solutions for the chapter 17.4 exercises.

Exercise 1 (written part). 6 * 7e9 * 1e12 = 4.2e22 FLOPs and 1e12 / 7e9 is about
143 tokens per parameter, far above the roughly 20 of the compute-optimal rule.
That is not an error: a model trained for deployment is often trained on more
tokens than the compute-optimal rule suggests, because a smaller model is
cheaper to serve every time it is used. The rule answers "best model for a
training budget", not "best model to deploy".

Exercise 2 (written). Established: several independent groups reproduced it as
a consistent empirical pattern (for example, loss falls smoothly with scale in
the ranges studied); no accepted mechanism explains it. Contested: results exist but depend on setup (for example,
how much of a benchmark gain comes from reasoning versus memorised test data).
Unknown: no evidence either way (for example, any claim about what a system not
yet built will do).

Exercise 4 (written). The plug-in estimate 1 - (1 - c/n)^k is biased low:
the function x -> 1 - (1 - x)^k is concave, so by Jensen's inequality the
expectation of the function of the noisy estimate c/n is below the function of
its expectation. The unbiased estimator 1 - C(n-c, k)/C(n, k) removes that bias.

Exercise 5 (written). Voting raises accuracy exactly when the mean over
questions of [P(majority right) - p_i] is positive, where p_i is the single-
sample accuracy on question i. Roughly, that happens when more of the
questions have p_i above 0.5 (where voting helps) than below 0.5 (where it
hurts), weighted by how far from 0.5 they are.

Exercise 6 (written). Useful checks: who measured it, on what benchmark, with
how many runs, against which baselines, with what test-time budget, whether the
benchmark could have leaked into training data, and whether anyone outside the
authors has reproduced it.
"""
from __future__ import annotations

import numpy as np

from frontier import kv_cache_bytes, majority_vote_accuracy, majority_vote_mixed, pass_at_k, weights_bytes  # noqa: F401


def max_batch_size(memory_gb: float, n_params: float, layers: int, kv_heads: int,
                   head_dim: int, seq_len: int, bytes_per_value: float = 2.0) -> int:
    """Largest batch whose KV cache fits in memory left after storing the weights."""
    free = memory_gb * 1e9 - weights_bytes(n_params, bytes_per_value)
    per_sequence = kv_cache_bytes(layers, kv_heads, head_dim, seq_len, 1, bytes_per_value)
    return max(0, int(free // per_sequence))


def pass_at_k_check(p: float, n: int, k: int, problems: int = 20000, seed: int = 0) -> tuple[float, float]:
    """Mean of the pass@k estimator over simulated problems, and the true 1 - (1 - p)^k."""
    rng = np.random.default_rng(seed)
    cs = rng.binomial(n, p, size=problems)
    est = float(np.mean([pass_at_k(n, int(c), k) for c in cs]))
    return est, 1 - (1 - p) ** k
