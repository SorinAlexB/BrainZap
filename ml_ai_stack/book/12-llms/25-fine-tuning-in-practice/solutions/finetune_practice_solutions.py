"""Solutions to the exercises of chapter 12.25."""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from finetune_practice import (accuracy, digits_split, grads_accumulated, grads_full_batch, subset,  # noqa: E402
                               train, training_memory, transformer_activation_bytes)


def budget_13b() -> dict[str, float]:
    """Full: 13e9 * 16 = 208 GB. LoRA: 26 GB of frozen bf16 weights + 25e6 * 16 bytes = 26.4 GB.
    QLoRA: 6.5 GB of 4-bit weights + 25e6 * (2 adapter weight + 2 grad + 8 Adam + 4 master) = 6.9 GB."""
    n, a = 13e9, 25e6
    return {"full": training_memory(n, n, "bf16").gb()["total"],
            "lora": training_memory(n, a, "bf16").gb()["total"],
            "qlora": training_memory(n, a, "int4").gb()["total"]}


def min_gpus(total_bytes: float, gpu_bytes: float, usable: float = 0.9) -> int:
    """Ceiling of total / (usable * per-GPU memory). 208 GB on 80 GB GPUs at 90 percent usable: 3."""
    return math.ceil(total_bytes / (usable * gpu_bytes))


def longest_sequence(gpu_gb: float) -> int:
    """Largest multiple of 256 whose activations fit next to the QLoRA state of step 1.

    Activations grow as s * (34 h + 5 a s): linearly at first and then quadratically, because of the
    attention matrix. Doubling the memory therefore buys much less than double the length, which is why
    long-context training needs checkpointing and attention kernels that never store the s x s matrix.
    """
    state = training_memory(7e9, 16_777_216, "int4").total
    budget = gpu_gb * 1e9 - state
    s = 0
    while transformer_activation_bytes(s + 256, 1, 4096, 32, 32) <= budget:
        s += 256
    return s


def best_replay(fracs=(0.0, 0.1, 0.25, 0.5, 0.75)) -> tuple[float, dict[float, float]]:
    """Fine-tune on digits 5-9 with each replay fraction of digits 0-4 and score overall test accuracy.

    Replay protects the old task but takes batch slots from the new one: at 0.75 only a quarter of each
    batch teaches task B, so B is learned more slowly in the same number of steps. The best overall
    accuracy is in between.
    """
    torch.set_num_threads(1)
    xtr, xte, ytr, yte = digits_split(0)
    xa, ya = subset(xtr, ytr, range(5))
    xb, yb = subset(xtr, ytr, range(5, 10))
    from finetune_practice import make_net
    base = train(make_net(0), xa, ya, steps=400, lr=3e-3)
    scores = {}
    for f in fracs:
        m = train(copy.deepcopy(base), xb, yb, 300, 1e-3, seed=1, replay=(xa, ya), replay_frac=f)
        scores[f] = round(accuracy(m, xte, yte), 3)
    best = max(scores, key=scores.get)
    return best, scores


def accumulation_gap_with_batchnorm(k: int = 4) -> float:
    """With batch norm, each micro-batch is normalised with its own mean and variance, so the network
    computes a different function per micro-batch and the gradients differ from the full batch.
    Fixes: use layer norm or group norm (no batch statistics), or synchronise the statistics across
    micro-batches (as SyncBatchNorm does across devices), or freeze the statistics when fine-tuning.
    """
    torch.manual_seed(0)
    net = nn.Sequential(nn.Linear(64, 32), nn.BatchNorm1d(32), nn.ReLU(), nn.Linear(32, 10))
    xtr, _, ytr, _ = digits_split(0)
    x, y = xtr[:64], ytr[:64]
    g_full = grads_full_batch(net, x, y)
    g_acc = grads_accumulated(net, x, y, micro=k)
    return (g_full - g_acc).abs().max().item()
