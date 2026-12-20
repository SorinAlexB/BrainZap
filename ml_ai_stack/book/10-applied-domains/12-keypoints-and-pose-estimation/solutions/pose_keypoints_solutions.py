"""Solutions to the exercises of chapter 10.12."""
from __future__ import annotations

import itertools

import numpy as np
import torch


def oks_distance(area: float, kappa: float, target: float) -> float:
    """exp(-d^2 / (2 s^2 k^2)) = target gives d = sqrt(-2 s^2 k^2 ln(target)): the error a joint may have and
    still score `target`. It grows with the square root of the area, i.e. linearly with object size."""
    return float(np.sqrt(-2 * area * kappa ** 2 * np.log(target)))


def pck_normalised(pred: np.ndarray, true: np.ndarray, ref_len: np.ndarray, alpha: float = 0.5) -> float:
    """PCKh-style: a joint is correct if its error is at most alpha times a per-instance reference length
    (the head segment for PCKh, the torso for PCK@torso). pred, true: (n, J, 2); ref_len: (n,)."""
    d = np.linalg.norm(pred - true, axis=-1)
    return float((d <= alpha * ref_len[:, None]).mean())


def soft_argmax_torch(hm: torch.Tensor, beta: float = 1.0) -> torch.Tensor:
    """(B, J, H, W) heatmaps -> (B, J, 2) expected (x, y) under softmax(beta * hm). Differentiable, so the
    loss can be put on coordinates while the network still predicts heatmaps."""
    B, J, H, W = hm.shape
    p = torch.softmax(beta * hm.reshape(B, J, -1), dim=-1).reshape(B, J, H, W)
    xs = torch.arange(W, dtype=hm.dtype)
    ys = torch.arange(H, dtype=hm.dtype)
    return torch.stack([(p.sum(2) * xs).sum(-1), (p.sum(3) * ys).sum(-1)], -1)


def all_lifts(p2d: np.ndarray, bones=(1.0, 0.8)) -> list[np.ndarray]:
    """Every 3-D pose (shoulder at depth 0) consistent with one orthographic 2-D arm and known bone lengths:
    each bone's depth change is +|dz| or -|dz|, so there are 2^bones of them."""
    dz = [np.sqrt(max(L ** 2 - float(((p2d[k + 1] - p2d[k]) ** 2).sum()), 0.0)) for k, L in enumerate(bones)]
    out = []
    for signs in itertools.product([1, -1], repeat=len(bones)):
        z = np.concatenate([[0.0], np.cumsum(np.array(signs) * dz)])
        out.append(np.column_stack([p2d, z]))
    return out


def flip_index(names: list[str]) -> list[int]:
    """The permutation that maps each joint to its mirror image: left_x <-> right_x, others to themselves.
    Apply it to the channels of the flipped image's heatmaps before averaging."""
    idx = {n: i for i, n in enumerate(names)}
    out = []
    for n in names:
        if n.startswith("left_"):
            out.append(idx["right_" + n[5:]])
        elif n.startswith("right_"):
            out.append(idx["left_" + n[6:]])
        else:
            out.append(idx[n])
    return out
