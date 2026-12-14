"""DETR-style set prediction (chapter 10.2): generalized IoU, Hungarian matching, the set loss.

Boxes are (x1, y1, x2, y2) tensors. N queries each predict class logits (K real classes plus a
final "no object" class) and a box; the targets are a set of (class, box) pairs.
"""
from __future__ import annotations

import itertools

import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment


def pairwise_giou(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """GIoU = IoU - |C minus union| / |C| for every pair, shape (len(a), len(b)); C is the enclosing box."""
    area = lambda x: (x[:, 2] - x[:, 0]).clamp(min=0) * (x[:, 3] - x[:, 1]).clamp(min=0)
    lt, rb = torch.max(a[:, None, :2], b[None, :, :2]), torch.min(a[:, None, 2:], b[None, :, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    union = area(a)[:, None] + area(b)[None] - inter
    iou = inter / union
    clt, crb = torch.min(a[:, None, :2], b[None, :, :2]), torch.max(a[:, None, 2:], b[None, :, 2:])
    c_area = (crb - clt).prod(-1)
    return iou - (c_area - union) / c_area


def matching_cost(logits: torch.Tensor, boxes: torch.Tensor, tgt_labels: torch.Tensor, tgt_boxes: torch.Tensor,
                  w_class: float = 1.0, w_l1: float = 5.0, w_giou: float = 2.0) -> torch.Tensor:
    """Cost matrix (N queries, T targets): -prob of the target class + L1 box distance - GIoU, weighted."""
    prob = logits.softmax(-1)
    c_class = -prob[:, tgt_labels]
    c_l1 = torch.cdist(boxes, tgt_boxes, p=1)
    c_giou = -pairwise_giou(boxes, tgt_boxes)
    return w_class * c_class + w_l1 * c_l1 + w_giou * c_giou


def hungarian(cost: torch.Tensor) -> tuple[np.ndarray, np.ndarray]:
    """(query indices, target indices) of the minimum-cost one-to-one assignment of every target."""
    q, t = linear_sum_assignment(cost.detach().numpy())
    return q, t


def brute_force_cost(cost: torch.Tensor) -> float:
    """Minimum total cost over all injective assignments of the T targets to N >= T queries (small N only)."""
    n, t = cost.shape
    return min(sum(cost[q, j].item() for j, q in enumerate(perm)) for perm in itertools.permutations(range(n), t))


def set_loss(logits: torch.Tensor, boxes: torch.Tensor, tgt_labels: torch.Tensor, tgt_boxes: torch.Tensor,
             no_object_weight: float = 0.1, w_l1: float = 5.0, w_giou: float = 2.0) -> torch.Tensor:
    """Hungarian loss: class cross-entropy for all queries (unmatched ones target "no object", down-weighted
    because they are the majority) plus L1 and GIoU box losses on matched pairs only."""
    n, k1 = logits.shape
    q, t = hungarian(matching_cost(logits, boxes, tgt_labels, tgt_boxes, 1.0, w_l1, w_giou))
    target = torch.full((n,), k1 - 1, dtype=torch.long)       # last class = no object
    target[torch.as_tensor(q)] = tgt_labels[torch.as_tensor(t)]
    weight = torch.ones(k1)
    weight[-1] = no_object_weight
    l_cls = F.cross_entropy(logits, target, weight=weight)
    mq, mt = torch.as_tensor(q), torch.as_tensor(t)
    l_l1 = (boxes[mq] - tgt_boxes[mt]).abs().sum(-1).mean()
    l_giou = (1 - pairwise_giou(boxes[mq], tgt_boxes[mt]).diagonal()).mean()
    return l_cls + w_l1 * l_l1 + w_giou * l_giou


def fit_free_queries(tgt_labels: torch.Tensor, tgt_boxes: torch.Tensor, n_queries: int = 4, n_classes: int = 3,
                     steps: int = 400, seed: int = 0, lr: float = 0.05):
    """Optimise N free (logits, box) outputs against one target set with the set loss; returns (logits, boxes)."""
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(n_queries, n_classes + 1, generator=g).requires_grad_(True)
    raw = (torch.rand(n_queries, 4, generator=g) * 0.5 + 0.25).requires_grad_(True)
    opt = torch.optim.Adam([logits, raw], lr=lr)
    for _ in range(steps):
        xy = raw[:, :2]
        boxes = torch.cat([xy, xy + raw[:, 2:].abs() + 0.01], 1)        # keep x2 > x1, y2 > y1
        loss = set_loss(logits, boxes, tgt_labels, tgt_boxes)
        opt.zero_grad(); loss.backward(); opt.step()
    xy = raw[:, :2]
    return logits.detach(), torch.cat([xy, xy + raw[:, 2:].abs() + 0.01], 1).detach()
