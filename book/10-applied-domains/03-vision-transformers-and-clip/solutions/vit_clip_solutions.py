"""Reference solutions for the chapter 10.3 exercises.

Exercise 1. 224x224 with p = 16: 14 * 14 = 196 patches, 197 tokens with [CLS].
With p = 8: 28 * 28 = 784 patches, 785 tokens. Self-attention scores per head
and layer grow with tokens^2: 785^2 / 197^2 = 15.9, so halving the patch size
makes attention about 16x more expensive (the MLPs only 4x).

Exercise 2. Self-attention and the per-token MLP treat the tokens as a set:
permuting the inputs permutes the outputs in the same way, and the [CLS]
output does not change. Position embeddings are the only source of "where",
so without them a ViT sees the image as a bag of patches: it can recognise
which patches occur but not how they are arranged.

Exercise 3. Logistic regression on the 64 raw pixels scores 0.969 on the
README split; the TinyViT of Step 3 scores 0.944. With 1,347 training images
the ViT has to learn from data what a linear model on pixels gets for free:
digits of one class occupy similar pixel positions, so a fixed linear readout
of position already works. A ViT has weak built-in assumptions (no locality,
no translation structure beyond what position embeddings learn), which is a
handicap on small data; its advantage appears only with large pretraining sets.

Exercise 4. For the Step 5 TinyCLIP (test images as queries, training images
as the database, image embeddings only), Recall@1 = 0.956 and Recall@5 = 0.976.

Exercise 5. Each pair's term depends only on that pair's logit, so there is no
row or column normalisation. Devices can compute their blocks of the N x N
matrix independently and sum, instead of gathering all embeddings to compute a
softmax over full rows.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression

from vit_clip import TinyViT


def num_tokens(h: int, w: int, patch: int, cls: bool = True) -> int:
    """Number of ViT input tokens for an h x w image."""
    return (h // patch) * (w // patch) + int(cls)


def vit_cls_without_positions(vit: TinyViT, images: torch.Tensor, perm: torch.Tensor | None = None) -> torch.Tensor:
    """[CLS] features of `vit` with position embeddings removed, optionally permuting the patch tokens."""
    tokens = vit.embed(images)
    if perm is not None:
        tokens = tokens[:, perm]
    cls = vit.cls.expand(len(images), -1, -1)
    x = torch.cat([cls, tokens], dim=1)
    return vit.norm(vit.encoder(x)[:, 0])


def pixel_logreg_accuracy(x_train, y_train, x_test, y_test) -> float:
    """Baseline: multinomial logistic regression on the raw pixels."""
    clf = LogisticRegression(max_iter=5000).fit(x_train.reshape(len(x_train), -1), y_train)
    return float(clf.score(x_test.reshape(len(x_test), -1), y_test))


def recall_at_k(sim: torch.Tensor, labels_q: torch.Tensor, labels_db: torch.Tensor, k: int = 1) -> float:
    """Fraction of queries (rows of sim) whose top-k database items include one with the same label."""
    top = sim.topk(k, dim=1).indices
    return (labels_db[top] == labels_q[:, None]).any(dim=1).float().mean().item()


def siglip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, scale: float, bias: float) -> torch.Tensor:
    """Sigmoid loss of SigLIP (Zhai et al. 2023): an independent binary decision for every pair.

    L = -(1/N) sum_ij log sigmoid(z_ij * (scale * u_i . v_j + bias)), z_ij = +1 if i == j else -1.
    """
    u = F.normalize(image_emb, dim=-1)
    v = F.normalize(text_emb, dim=-1)
    logits = scale * u @ v.T + bias
    z = 2 * torch.eye(len(u)) - 1
    return -F.logsigmoid(z * logits).sum() / len(u)


def siglip_loss_reference(image_emb: np.ndarray, text_emb: np.ndarray, scale: float, bias: float) -> float:
    """Loop version of siglip_loss, for testing."""
    u = image_emb / np.linalg.norm(image_emb, axis=1, keepdims=True)
    v = text_emb / np.linalg.norm(text_emb, axis=1, keepdims=True)
    n = len(u)
    total = 0.0
    for i in range(n):
        for j in range(n):
            z = 1.0 if i == j else -1.0
            t = z * (scale * float(u[i] @ v[j]) + bias)
            total += math.log1p(math.exp(-t))        # -log sigmoid(t)
    return total / n
