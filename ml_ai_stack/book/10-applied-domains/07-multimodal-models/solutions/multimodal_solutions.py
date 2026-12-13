"""Reference solutions for the chapter 10.7 exercises.

Exercise 1 (written part). If every logit is equal (temperature scale 0), each row is a uniform
distribution over N texts, so the loss is log N in both directions. With a large scale and random
low-dimensional embeddings (here 16 dimensions) the loss starts above log N, because the softmax is
confidently wrong. In CLIP-width embeddings random cosines are about 1/sqrt(d), so the start is near log N.

Exercise 2 (written part). For one row, loss = -s_ii + log sum_j exp(s_ij), so d loss / d s_ij =
softmax(s_i)_j - [i = j]. Averaging over N rows divides by N. The gradient pulls the matching
logit up by (1 - p_ii) and pushes each wrong logit down by p_ij: hard negatives (large p_ij) are pushed most.

Exercise 4 (written part). At initialisation tanh(0) = 0, so the layer returns x unchanged and a
pretrained language model behaves as before. The gradient with respect to the gate is generally nonzero
(it is the inner product of the output gradient with the attention output), so the gate can learn to open;
the gradients of the attention weights are zero at that instant but become nonzero as soon as the gate moves.

Exercise 5 (written part). Each (i, j) term depends only on its own pair, with label +1 on the
diagonal and -1 elsewhere, so the loss is a sum of independent binary classifications and needs no
normalization over the batch. Negatives outnumber positives N - 1 to 1, which is why a negative bias
b helps at the start.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def random_init_loss(n: int) -> float:
    """Loss of the symmetric InfoNCE when all logits are equal."""
    return math.log(n)


def info_nce_logit_grad(logits: torch.Tensor) -> torch.Tensor:
    """d/ds of the image->text half of the loss, (1/N) sum_i [-s_ii + log sum_j exp s_ij]."""
    n = len(logits)
    return (torch.softmax(logits, dim=1) - torch.eye(n)) / n


def recall_at_k(sim: torch.Tensor, k: int) -> float:
    """Fraction of rows i whose matching column i is among the k highest-scoring columns."""
    topk = sim.topk(k, dim=1).indices
    target = torch.arange(len(sim))[:, None]
    return (topk == target).any(dim=1).float().mean().item()


def identity_at_init_and_gate_grad(layer: torch.nn.Module, x: torch.Tensor, image_tokens: torch.Tensor) -> tuple[float, float]:
    """(max |layer(x) - x|, |d loss / d gate|) for loss = sum of outputs squared, at the layer's current state."""
    layer.zero_grad()
    out = layer(x, image_tokens)
    diff = (out - x).abs().max().item()
    (out ** 2).sum().backward()
    return diff, abs(layer.gate.grad.item())


def sigmoid_loss_bce(image_emb: torch.Tensor, text_emb: torch.Tensor, t: float, b: float) -> torch.Tensor:
    """SigLIP loss as a binary cross-entropy over all N^2 pairs, summed and divided by N."""
    img, txt = F.normalize(image_emb, dim=-1), F.normalize(text_emb, dim=-1)
    logits = t * img @ txt.T + b
    labels = torch.eye(len(img))
    return F.binary_cross_entropy_with_logits(logits, labels, reduction="sum") / len(img)


def permute_group(lists, tokens, seed=0):
    """Exercise 6: shuffle which rows carry the whole group `tokens`; the rows keep every other token."""
    import numpy as np

    tokens = list(tokens)
    rng = np.random.default_rng(seed)
    has = rng.permutation(np.array([all(t in row for t in tokens) for row in lists]))
    out = []
    for row, h in zip(lists, has):
        base = [x for x in row if x not in tokens]
        out.append(base + tokens if h else base)
    return out
