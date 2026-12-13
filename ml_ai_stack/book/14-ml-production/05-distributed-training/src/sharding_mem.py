"""Memory arithmetic for ZeRO and FSDP, and a sharded Adam step (chapter 14.5)."""
from __future__ import annotations

import numpy as np

GB = 1e9


def model_state_bytes_per_param(zero_stage: int, dp: int, k_optimizer: int = 12,
                                param_bytes: int = 2, grad_bytes: int = 2) -> float:
    """Bytes of model state per parameter on one data-parallel rank (Rajbhandari et al. 2020).

    Mixed-precision Adam keeps 2-byte weights and gradients plus K = 12 bytes of optimizer
    state (fp32 master weights, momentum, variance). Stage 0 replicates all of it; stage 1
    shards the optimizer state over dp ranks, stage 2 also the gradients, stage 3 also the
    weights. Activations, buffers and fragmentation are not included.
    """
    if zero_stage == 0:
        return param_bytes + grad_bytes + k_optimizer
    if zero_stage == 1:
        return param_bytes + grad_bytes + k_optimizer / dp
    if zero_stage == 2:
        return param_bytes + (grad_bytes + k_optimizer) / dp
    if zero_stage == 3:
        return (param_bytes + grad_bytes + k_optimizer) / dp
    raise ValueError("zero_stage must be 0, 1, 2 or 3")


def per_gpu_state_gb(n_params: float, zero_stage: int, dp: int, tp: int = 1, pp: int = 1) -> float:
    """Model-state GB per GPU: tensor and pipeline parallelism split the model first,
    ZeRO then shards what is left across the dp replicas."""
    return n_params / (tp * pp) * model_state_bytes_per_param(zero_stage, dp) / GB


def comm_volume_per_step(n_params: float, zero_stage: int, grad_bytes: int = 2) -> float:
    """Bytes each rank must send per step, in units of the gradient size.

    Plain data parallel (stage 0) and ZeRO stages 1 and 2: a reduce-scatter plus an
    all-gather of 2 * Psi elements' worth, i.e. 2x. Stage 3 adds a second all-gather of the
    weights (forward and backward each gather them): 3x (Rajbhandari et al. 2020).
    """
    unit = n_params * grad_bytes
    return (3.0 if zero_stage == 3 else 2.0) * unit


def adam_update(p, g, m, v, t, lr=1e-3, b1=0.9, b2=0.999, eps=1e-8):
    """One Adam step for arrays p (in place), moments m, v (in place). t starts at 1."""
    m *= b1
    m += (1 - b1) * g
    v *= b2
    v += (1 - b2) * g * g
    mhat = m / (1 - b1 ** t)
    vhat = v / (1 - b2 ** t)
    p -= lr * mhat / (np.sqrt(vhat) + eps)


class ShardedAdam:
    """ZeRO stage 1/2 in miniature: each of `ranks` workers owns a slice of m, v and of the parameters.

    step(params, grads_per_rank): the per-rank gradients are averaged (the reduce-scatter
    gives each rank only its slice of the average), each rank updates its slice using only
    its own optimizer-state slice, and the slices are concatenated (the all-gather).
    """

    def __init__(self, n: int, ranks: int, **adam_kw):
        self.slices = np.array_split(np.arange(n), ranks)
        self.m = [np.zeros(len(s)) for s in self.slices]
        self.v = [np.zeros(len(s)) for s in self.slices]
        self.t = 0
        self.kw = adam_kw

    def state_elements_per_rank(self) -> list[int]:
        return [m.size + v.size for m, v in zip(self.m, self.v)]

    def step(self, params: np.ndarray, grads_per_rank: list[np.ndarray]) -> np.ndarray:
        self.t += 1
        avg = np.mean(grads_per_rank, axis=0)
        new = params.copy()
        for r, idx in enumerate(self.slices):
            shard_p = new[idx]                       # fancy indexing copies
            adam_update(shard_p, avg[idx], self.m[r], self.v[r], self.t, **self.kw)
            new[idx] = shard_p                       # "all-gather": write the slice back
        return new
