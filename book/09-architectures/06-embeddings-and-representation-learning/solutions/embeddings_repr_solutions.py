"""Reference solutions for the chapter 9.6 exercises.

Exercise 1 (numbers). GPT-2 small's token table is 50,257 x 768 = 38,597,376 parameters,
154.4 MB in float32 (77.2 MB in float16). Multiplying a one-hot row by the table costs
50,257 x 768 multiply-adds per token, all but 768 of them by zero; the lookup copies 768 numbers.

Exercise 4 (numbers). With 10 labels per class, cosine 1-nearest-neighbour accuracy on the
test digits is 0.904 for raw pixels and 0.852 for the contrastive encoder; on the test digits
shifted one pixel right it is 0.441 and 0.691: the same pattern as the linear probe.

Exercise 2. The dot product q . e = |q| |e| cos(angle) grows with the length of e, so a
long vector can be the "nearest" item to every query even when its direction is unrelated.
Cosine similarity divides the length out. Frequent items and tokens often get long
embeddings, which is why retrieval usually normalizes first.

Exercise 5 (numbers, see embeddings_repr_solutions.alignment / uniformity). On the test
digits, with two views per image drawn by `augment` (generator seed 0) and uniformity
computed on all 2 x 540 views together: the random encoder has alignment 0.53 and
uniformity -1.12, the contrastive encoder alignment 0.38 and uniformity -1.25. Lower is
better for both:
training pulls the two views of an image together and spreads different images over the
sphere, which is what the NT-Xent loss rewards (Wang and Isola 2020 show its two parts
approach these two terms as the number of negatives grows).
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F


# ---- Exercise 1 ---------------------------------------------------------------------------------

def embedding_table_bytes(vocab: int, dim: int, bytes_per_value: int = 4) -> int:
    """Memory of a vocab x dim table."""
    return vocab * dim * bytes_per_value


# ---- Exercise 2 ---------------------------------------------------------------------------------

def top_k(E: np.ndarray, q: np.ndarray, k: int, metric: str = "cosine") -> list[int]:
    """Indices of the k rows of E with the largest dot product or cosine similarity with q."""
    if metric == "dot":
        scores = E @ q
    elif metric == "cosine":
        scores = (E @ q) / (np.linalg.norm(E, axis=1) * np.linalg.norm(q))
    else:
        raise ValueError(metric)
    return [int(i) for i in np.argsort(-scores, kind="stable")[:k]]


# ---- Exercise 3 ---------------------------------------------------------------------------------

def embedding_bag_mean(ids: np.ndarray, offsets: np.ndarray, table: np.ndarray) -> np.ndarray:
    """Mean of the embeddings of each bag; bag b is ids[offsets[b]:offsets[b + 1]] (last bag runs to the end).

    Same as torch.nn.EmbeddingBag(mode="mean"); an empty bag gives a zero vector.
    """
    ends = list(offsets[1:]) + [len(ids)]
    out = np.zeros((len(offsets), table.shape[1]))
    for b, (s, e) in enumerate(zip(offsets, ends)):
        if e > s:
            out[b] = table[ids[s:e]].mean(0)
    return out


# ---- Exercise 4 ---------------------------------------------------------------------------------

def knn_probe(F_train: np.ndarray, y_train: np.ndarray, F_test: np.ndarray, y_test: np.ndarray,
              k: int = 1) -> float:
    """Accuracy of k-nearest-neighbour voting under cosine similarity (ties go to the smaller label)."""
    A = F_train / np.linalg.norm(F_train, axis=1, keepdims=True)
    B = F_test / np.linalg.norm(F_test, axis=1, keepdims=True)
    sims = B @ A.T
    nn_idx = np.argsort(-sims, axis=1, kind="stable")[:, :k]
    votes = y_train[nn_idx]
    pred = np.array([np.bincount(v).argmax() for v in votes])
    return float((pred == y_test).mean())


# ---- Exercise 5 ---------------------------------------------------------------------------------

def alignment(z1: torch.Tensor, z2: torch.Tensor) -> float:
    """Mean squared distance between L2-normalized features of positive pairs (alpha = 2)."""
    z1, z2 = F.normalize(z1, dim=1), F.normalize(z2, dim=1)
    return (z1 - z2).pow(2).sum(1).mean().item()


def uniformity(z: torch.Tensor, t: float = 2.0) -> float:
    """log of the mean of exp(-t |z_i - z_j|^2) over pairs i < j of L2-normalized features."""
    z = F.normalize(z, dim=1)
    return torch.pdist(z).pow(2).mul(-t).exp().mean().log().item()
