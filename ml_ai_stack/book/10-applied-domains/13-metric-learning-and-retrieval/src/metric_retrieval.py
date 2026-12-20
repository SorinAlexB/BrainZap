"""Metric learning for open-set recognition, face-style verification and identification, and image
retrieval: synthetic identities, a classifier baseline, triplet loss with batch-hard mining, ArcFace,
verification curves (EER, TAR at FAR), rank-1 identification with rejection, mean average precision,
query expansion and perceptual hashing. Chapter 10.13."""
from __future__ import annotations

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from scipy import ndimage as ndi

SIZE = 16


# ---------------------------------------------------------------- data
def identity_prototypes(n: int, seed: int = 0) -> np.ndarray:
    """n smooth random 16 x 16 patterns: each plays the role of one person's face (or one product, one
    landmark)."""
    rng = np.random.default_rng(seed)
    protos = ndi.gaussian_filter(rng.normal(size=(n, SIZE, SIZE)), sigma=(0, 1.6, 1.6))
    protos -= protos.mean(axis=(1, 2), keepdims=True)
    return protos / protos.std(axis=(1, 2), keepdims=True)


def augment(proto: np.ndarray, rng: np.random.Generator, strength: float = 0.6) -> np.ndarray:
    """One 'photo' of an identity: random rotation, zoom, shift, contrast, brightness, an occluding patch
    (sunglasses, a hand) and sensor noise."""
    img = ndi.rotate(proto, rng.uniform(-25, 25) * strength, reshape=False, mode="nearest", order=1)
    z = 1 + rng.uniform(-0.15, 0.15) * strength
    c = (SIZE - 1) / 2
    img = ndi.affine_transform(img, np.eye(2) / z, offset=c - c / z, mode="nearest", order=1)
    img = ndi.shift(img, rng.uniform(-3, 3, 2) * strength, mode="nearest", order=1)
    img = img * rng.uniform(1 - 0.4 * strength, 1 + 0.4 * strength) + rng.uniform(-0.7, 0.7) * strength
    if strength > 0 and rng.random() < 0.3:
        y0, x0 = rng.integers(0, SIZE - 4, 2)
        img[y0:y0 + 4, x0:x0 + 4] = rng.normal()
    return img + 0.3 * strength * rng.normal(size=img.shape)


def make_identities(n_ids: int, per_id: int, seed: int = 0, offset: int = 0):
    """Images (n_ids * per_id, 1, 16, 16) and labels offset..offset + n_ids - 1."""
    rng = np.random.default_rng(seed + 1000)
    protos = identity_prototypes(n_ids, seed)
    x = np.array([augment(p, rng) for p in protos for _ in range(per_id)])
    y = np.repeat(np.arange(n_ids) + offset, per_id)
    return torch.tensor(x[:, None], dtype=torch.float32), torch.tensor(y)


# ---------------------------------------------------------------- networks
class Embedder(nn.Module):
    """A small CNN that maps an image to a d-dimensional embedding (not normalised; callers normalise)."""

    def __init__(self, dim: int = 32, width: int = 32):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(1, width, 3, padding=1), nn.BatchNorm2d(width), nn.ReLU(), nn.MaxPool2d(2),
                               nn.Conv2d(width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
                               nn.MaxPool2d(2),
                               nn.Conv2d(2 * width, 2 * width, 3, padding=1), nn.BatchNorm2d(2 * width), nn.ReLU(),
                               nn.Flatten(), nn.Linear(2 * width * 16, dim))

    def forward(self, x):
        return self.f(x)


def embed(model: nn.Module, x: torch.Tensor) -> np.ndarray:
    """L2-normalised embeddings in eval mode."""
    model.eval()
    with torch.no_grad():
        return F.normalize(model(x), dim=1).numpy()


# ---------------------------------------------------------------- losses
def triplet_loss_batch_hard(z: torch.Tensor, y: torch.Tensor, margin: float = 0.2) -> torch.Tensor:
    """For each anchor, the hardest positive (farthest same-label) and hardest negative (closest other-label)
    in the batch: mean of max(0, d(a, p) - d(a, n) + margin) on normalised embeddings."""
    z = F.normalize(z, dim=1)
    d = torch.cdist(z, z)
    same = y[:, None] == y[None, :]
    eye = torch.eye(len(y), dtype=torch.bool)
    pos = (d * (same & ~eye)).max(1).values
    neg = d.masked_fill(same, float("inf")).min(1).values
    return F.relu(pos - neg + margin).mean()


class ArcFaceHead(nn.Module):
    """Additive angular margin: logits s * cos(theta_y + m) for the true class and s * cos(theta_j) for the
    others, where theta is the angle between the normalised embedding and the normalised class weight."""

    def __init__(self, dim: int, classes: int, s: float = 16.0, m: float = 0.3):
        super().__init__()
        self.W = nn.Parameter(torch.randn(classes, dim) * 0.1)
        self.s, self.m = s, m

    def forward(self, z: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        cos = F.normalize(z, dim=1) @ F.normalize(self.W, dim=1).T
        if y is None:
            return self.s * cos
        theta = torch.acos(cos.clamp(-1 + 1e-6, 1 - 1e-6))
        target = torch.cos(theta + self.m)
        onehot = F.one_hot(y, cos.shape[1]).bool()
        return self.s * torch.where(onehot, target, cos)


def pk_batches(y: torch.Tensor, p: int, k: int, rng: np.random.Generator):
    """Yield index batches with p identities and k images of each: the sampling triplet mining needs."""
    labels = y.numpy()
    ids = np.unique(labels)
    by_id = {i: np.flatnonzero(labels == i) for i in ids}
    order = rng.permutation(ids)
    for s in range(0, len(order) - p + 1, p):
        yield np.concatenate([rng.choice(by_id[i], k, replace=False) for i in order[s:s + p]])


def train_embedder(x: torch.Tensor, y: torch.Tensor, method: str, epochs: int = 25, dim: int = 32,
                   seed: int = 0, lr: float = 2e-3) -> nn.Module:
    """method: 'softmax' (classifier, then use the features), 'triplet' (batch-hard) or 'arcface'."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = Embedder(dim)
    n_cls = int(y.max()) + 1
    head = ArcFaceHead(dim, n_cls) if method == "arcface" else nn.Linear(dim, n_cls)
    params = list(model.parameters()) + (list(head.parameters()) if method != "triplet" else [])
    opt = torch.optim.Adam(params, lr)
    for _ in range(epochs):
        model.train()
        for _rep in range(3):
            for idx in pk_batches(y, 16, 4, rng):
                z = model(x[idx])
                if method == "triplet":
                    loss = triplet_loss_batch_hard(z, y[idx])
                elif method == "arcface":
                    loss = F.cross_entropy(head(z, y[idx]), y[idx])
                else:
                    loss = F.cross_entropy(head(z), y[idx])
                opt.zero_grad()
                loss.backward()
                opt.step()
    return model


# ---------------------------------------------------------------- verification
def pair_scores(z: np.ndarray, y: np.ndarray):
    """Cosine similarity of every unordered pair, and whether the pair is the same identity."""
    s = z @ z.T
    iu = np.triu_indices(len(y), 1)
    return s[iu], (y[:, None] == y[None, :])[iu]


def roc_points(scores: np.ndarray, same: np.ndarray):
    """False accept rate and true accept rate at every threshold (descending scores)."""
    order = np.argsort(-scores)
    s = same[order]
    tar = np.cumsum(s) / s.sum()
    far = np.cumsum(~s) / (~s).sum()
    return far, tar, scores[order]


def equal_error_rate(scores: np.ndarray, same: np.ndarray) -> float:
    """The error rate at the threshold where false accepts equal false rejects."""
    far, tar, _ = roc_points(scores, same)
    frr = 1 - tar
    i = np.argmin(np.abs(far - frr))
    return float((far[i] + frr[i]) / 2)


def tar_at_far(scores: np.ndarray, same: np.ndarray, far_target: float):
    """True accept rate at the largest threshold whose false accept rate is at most far_target, and that
    threshold."""
    far, tar, thr = roc_points(scores, same)
    ok = np.flatnonzero(far <= far_target)
    i = ok[-1] if len(ok) else 0
    return float(tar[i]), float(thr[i])


# ---------------------------------------------------------------- identification and retrieval
def split_gallery_probe(y: np.ndarray, n_gallery: int = 1, seed: int = 0):
    """For each identity, n_gallery enrolment images; the rest are probes."""
    rng = np.random.default_rng(seed)
    g, p = [], []
    for i in np.unique(y):
        idx = rng.permutation(np.flatnonzero(y == i))
        g += list(idx[:n_gallery])
        p += list(idx[n_gallery:])
    return np.array(g), np.array(p)


def identify(zg: np.ndarray, yg: np.ndarray, zp: np.ndarray, threshold: float | None = None) -> np.ndarray:
    """1:N identification: the label of the most similar gallery image, or -1 if its similarity is below
    the threshold (an unknown person)."""
    s = zp @ zg.T
    best = s.argmax(1)
    out = yg[best].copy()
    if threshold is not None:
        out[s[np.arange(len(zp)), best] < threshold] = -1
    return out


def average_precision(relevant_sorted: np.ndarray) -> float:
    """AP of one ranked list: mean of precision@k over the ranks k of the relevant items."""
    hits = np.cumsum(relevant_sorted)
    ranks = np.flatnonzero(relevant_sorted) + 1
    return float((hits[relevant_sorted.astype(bool)] / ranks).mean()) if len(ranks) else 0.0


def retrieval_metrics(zq: np.ndarray, yq: np.ndarray, zd: np.ndarray, yd: np.ndarray, k: int = 1,
                      exclude_self: bool = False):
    """mAP and recall@k of querying a database by cosine similarity."""
    s = zq @ zd.T
    if exclude_self:
        np.fill_diagonal(s, -np.inf)
    order = np.argsort(-s, axis=1)
    rel = yd[order] == yq[:, None]
    if exclude_self:
        rel = rel[:, :-1]
    aps = [average_precision(r) for r in rel]
    return float(np.mean(aps)), float(rel[:, :k].any(1).mean())


def query_expansion(zq: np.ndarray, zd: np.ndarray, top: int = 3) -> np.ndarray:
    """Average query expansion: replace each query by the normalised mean of itself and its top results."""
    s = zq @ zd.T
    idx = np.argsort(-s, axis=1)[:, :top]
    new = zq + zd[idx].sum(1)
    return new / np.linalg.norm(new, axis=1, keepdims=True)


# ---------------------------------------------------------------- perceptual hashing
def dhash(img: np.ndarray, size: int = 8) -> np.ndarray:
    """Difference hash: shrink to size x (size + 1), compare each pixel with its right neighbour, giving a
    size^2-bit fingerprint that survives small changes in brightness, contrast and scale."""
    h, w = img.shape
    small = ndi.zoom(img, (size / h, (size + 1) / w), order=1)
    return (small[:, 1:] > small[:, :-1]).ravel()


def hamming(a: np.ndarray, b: np.ndarray) -> int:
    return int((a != b).sum())
