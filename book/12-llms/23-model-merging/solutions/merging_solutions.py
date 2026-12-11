"""Solutions to the exercises of chapter 12.23."""
from __future__ import annotations

import math
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from model_merging import concat_lora, lora_delta, trim  # noqa: E402


def exercise1_by_hand() -> dict[str, list[float]]:
    """tau_A = (1, 0, -2), tau_B = (0, 2, 0).

    Plain average of the two fine-tuned models: ((2+1)/2, (2+4)/2, (1+3)/2) = (1.5, 3, 2).
    Task arithmetic with lambda = 0.5: theta0 + 0.5 (tau_A + tau_B) = (1.5, 3, 2). They are equal because the
    average of theta0 + tau_i is theta0 + mean(tau_i), and 0.5 is 1/n for n = 2. They differ as soon as lambda
    is not 1/n (a sweep over lambda is the point of task arithmetic) or the vectors are pruned first.
    """
    base = torch.tensor([1.0, 2.0, 3.0])
    a, b = torch.tensor([2.0, 2.0, 1.0]), torch.tensor([1.0, 4.0, 3.0])
    ta, tb = a - base, b - base
    return {"tau_A": ta.tolist(), "tau_B": tb.tolist(), "average": ((a + b) / 2).tolist(),
            "arithmetic": (base + 0.5 * (ta + tb)).tolist()}


def linear_midpoint_length(norm: float, angle: float) -> float:
    """Two vectors of length `norm` at `angle` radians: |(a + b) / 2|^2 = norm^2 (2 + 2 cos angle) / 4 = norm^2 cos^2(angle/2)."""
    return norm * abs(math.cos(angle / 2))


def exercise2_midpoints() -> tuple[float, float]:
    """Linear midpoint of two length-3 vectors at 90 degrees: 3 cos 45 = 2.121. The SLERP midpoint stays on the arc: 3."""
    return linear_midpoint_length(3.0, math.pi / 2), 3.0


def ties_by_hand() -> list[float]:
    """keep = 0.5 keeps the two largest-magnitude entries of each vector:
    (4, 1, 0, -2) -> (4, 0, 0, -2); (-1, 2, 0, -4) -> (0, 2, 0, -4); (-1, 3, 5, 2) -> (0, 3, 5, 0).
    Entry 0: only 4 survives -> 4.  Entry 1: 2 and 3, both positive -> mean 2.5.  Entry 2: only 5 -> 5.
    Entry 3: -2 and -4 against 0: mass -6, both agree -> mean -3.
    Result: (4, 2.5, 5, -3)."""
    vs = [torch.tensor([4.0, 1.0, 0.0, -2.0]), torch.tensor([-1.0, 2.0, 0.0, -4.0]), torch.tensor([-1.0, 3.0, 5.0, 2.0])]
    trimmed = torch.stack([trim(v, 0.5) for v in vs])
    sign = torch.sign(trimmed.sum(0))
    agree = (torch.sign(trimmed) == sign) & (trimmed != 0)
    return ((trimmed * agree).sum(0) / agree.sum(0).clamp(min=1)).tolist()


def merged_weight(W: torch.Tensor, adapters: list[tuple[torch.Tensor, torch.Tensor, float]]) -> torch.Tensor:
    """W + sum of (alpha / r) B A over the adapters. Addition is commutative, so the order does not matter
    (unlike a merge that is applied to a changing base, such as sequential fine-tuning)."""
    out = W.clone()
    for B, A, alpha in adapters:
        out = out + lora_delta(B, A, alpha)
    return out


def merged_weight_concatenated(W: torch.Tensor, adapters: list[tuple[torch.Tensor, torch.Tensor, float]]) -> torch.Tensor:
    """The same result through one concatenated adapter of rank r1 + r2 (two adapters)."""
    (B1, A1, a1), (B2, A2, a2) = adapters
    B, A = concat_lora(B1, A1, a1, B2, A2, a2)
    return W + B @ A


def dare_variance(v: float, p: float) -> float:
    """Entry = v / (1 - p) with probability 1 - p, else 0.
    Mean: (1 - p) v / (1 - p) = v.  E[x^2] = (1 - p) v^2 / (1 - p)^2 = v^2 / (1 - p).
    Variance = v^2 / (1 - p) - v^2 = p v^2 / (1 - p).
    It grows without bound as p -> 1: at p = 0.99 the standard deviation of an entry is about 10 times |v|.
    The noise on one entry is independent of the others, so the noise in a sum over many entries grows like the square
    root of their number while the signal is a sum of aligned terms. A wide model with highly redundant deltas
    can absorb the noise; a network of ten thousand weights, each doing real work, cannot."""
    return p * v * v / (1.0 - p)


def dare_monte_carlo(v: float, p: float, n: int = 200_000, seed: int = 0) -> tuple[float, float]:
    g = torch.Generator().manual_seed(seed)
    x = (torch.rand(n, generator=g) >= p).float() * v / (1.0 - p)
    return x.mean().item(), x.var().item()
