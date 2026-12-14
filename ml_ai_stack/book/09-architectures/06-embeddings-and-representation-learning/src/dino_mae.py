"""DINO self-distillation and masked autoencoding on 8x8 digits (chapter 9.6)."""
from __future__ import annotations

import copy
import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from embeddings_repr import augment, make_encoder


# ---------------------------------------------------------------- DINO

def local_crop(x: torch.Tensor, gen: torch.Generator, size: int = 5) -> torch.Tensor:
    """A random size x size window of each (B, 64) image, resized back to 8x8 by bilinear interpolation, flattened."""
    B = x.shape[0]
    img = x.view(B, 1, 8, 8)
    oy = torch.randint(0, 8 - size + 1, (B,), generator=gen)
    ox = torch.randint(0, 8 - size + 1, (B,), generator=gen)
    rows = torch.arange(size)
    patch = img[torch.arange(B)[:, None, None], 0, (oy[:, None] + rows)[:, :, None], (ox[:, None] + rows)[:, None, :]]
    out = F.interpolate(patch[:, None], size=(8, 8), mode="bilinear", align_corners=False)
    return out.reshape(B, 64)


class DINOHead(nn.Module):
    """Encoder (64 -> 128 -> 32), a small MLP, L2 normalization, then K prototype vectors: the logits are the cosine
    similarities between the normalized feature and each (normalized) prototype, as in DINO's weight-normalized head."""

    def __init__(self, n_prototypes: int = 64, seed: int = 0) -> None:
        super().__init__()
        self.encoder = make_encoder(seed)
        self.mlp = nn.Sequential(nn.ReLU(), nn.Linear(32, 64), nn.BatchNorm1d(64), nn.GELU(), nn.Linear(64, 32))
        self.prototypes = nn.Parameter(torch.randn(n_prototypes, 32) / math.sqrt(32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = F.normalize(self.mlp(self.encoder(x)), dim=-1)
        return z @ F.normalize(self.prototypes, dim=-1).T


@torch.no_grad()
def ema_update(teacher: nn.Module, student: nn.Module, momentum: float) -> None:
    """teacher <- m * teacher + (1 - m) * student, parameter by parameter."""
    for pt, ps in zip(teacher.parameters(), student.parameters()):
        pt.mul_(momentum).add_(ps.detach(), alpha=1.0 - momentum)


def dino_loss(student_out: list[torch.Tensor], teacher_out: list[torch.Tensor], center: torch.Tensor,
              tau_s: float = 0.1, tau_t: float = 0.04, use_centering: bool = True) -> torch.Tensor:
    """Mean over (teacher view i, student view j != i) of the cross-entropy between the teacher's distribution
    softmax((t - center) / tau_t) and the student's softmax(s / tau_s). The teacher is not differentiated through.

    student_out lists the logits of every student view (the first len(teacher_out) are the global views the teacher
    also saw); teacher_out lists the global views only. use_centering=False skips the subtraction of `center`.
    """
    total, n = 0.0, 0
    for i, t in enumerate(teacher_out):
        p_t = F.softmax(((t - center) if use_centering else t).detach() / tau_t, dim=-1)
        for j, s in enumerate(student_out):
            if j == i:
                continue
            total = total + (-p_t * F.log_softmax(s / tau_s, dim=-1)).sum(-1).mean()
            n += 1
    return total / n


def entropy(p: torch.Tensor) -> torch.Tensor:
    return -(p * torch.log(p.clamp_min(1e-12))).sum(-1)


def train_dino(X: np.ndarray, epochs: int = 30, batch: int = 128, n_prototypes: int = 64, n_local: int = 4,
               lr: float = 1e-3, momentum: float = 0.996, center_momentum: float = 0.9, tau_s: float = 0.1,
               tau_t: float = 0.04, use_centering: bool = True, seed: int = 0):
    """Self-distillation without labels: a student sees 2 global and n_local local views, an EMA teacher the 2 global ones.

    Returns (student, teacher, history), history a list of per-epoch dicts with the loss, the mean per-image entropy of
    the teacher's output distribution, and the entropy of the batch-averaged teacher distribution (high = prototypes in use).
    """
    torch.manual_seed(seed)
    student = DINOHead(n_prototypes, seed)
    teacher = copy.deepcopy(student)
    for p in teacher.parameters():
        p.requires_grad_(False)
    opt = torch.optim.Adam(student.parameters(), lr=lr)
    center = torch.zeros(n_prototypes)
    gen = torch.Generator().manual_seed(seed)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    history = []
    for _ in range(epochs):
        tot = {"loss": 0.0, "per_image_entropy": 0.0, "mean_entropy": 0.0}
        nb = 0
        for idx in torch.randperm(len(Xt), generator=gen).split(batch):
            if len(idx) < 4:
                continue
            x = Xt[idx]
            g1, g2 = augment(x, gen), augment(x, gen)
            locs = [local_crop(augment(x, gen), gen) for _ in range(n_local)]
            with torch.no_grad():
                t_out = [teacher(g1), teacher(g2)]
            s_out = [student(v) for v in [g1, g2] + locs]
            loss = dino_loss(s_out, t_out, center, tau_s, tau_t, use_centering)
            opt.zero_grad()
            loss.backward()
            opt.step()
            ema_update(teacher, student, momentum)
            with torch.no_grad():
                t_cat = torch.cat(t_out)
                center = center_momentum * center + (1 - center_momentum) * t_cat.mean(0)
                p = F.softmax(((t_cat - center) if use_centering else t_cat) / tau_t, dim=-1)
                tot["loss"] += loss.item()
                tot["per_image_entropy"] += entropy(p).mean().item()
                tot["mean_entropy"] += entropy(p.mean(0)).item()
            nb += 1
        history.append({k: v / nb for k, v in tot.items()})
    return student, teacher, history


# ---------------------------------------------------------------- masked autoencoder

def random_patch_mask(n_patches: int, mask_ratio: float, gen: torch.Generator, batch: int = 1) -> torch.Tensor:
    """Boolean (batch, n_patches) mask, True = masked (hidden), with exactly round(mask_ratio * n_patches) True per row."""
    n_mask = int(round(mask_ratio * n_patches))
    noise = torch.rand(batch, n_patches, generator=gen)
    ranks = noise.argsort(1).argsort(1)
    return ranks < n_mask


def patchify(x: torch.Tensor, p: int = 2) -> torch.Tensor:
    """(B, 64) 8x8 images -> (B, (8/p)^2, p*p) non-overlapping patches in row-major order."""
    B = x.shape[0]
    g = 8 // p
    return x.view(B, g, p, g, p).permute(0, 1, 3, 2, 4).reshape(B, g * g, p * p)


class TinyMAE(nn.Module):
    """Masked autoencoder on 2x2 patches of 8x8 digits (16 patches).

    The encoder sees ONLY the visible patches (plus their position embeddings); a small decoder receives the encoded
    visible tokens, learned mask tokens at the hidden positions, and predicts pixels for every patch. The loss is the
    mean squared error on the masked patches only.
    """

    def __init__(self, dim: int = 48, p: int = 2) -> None:
        super().__init__()
        self.p, self.n = p, (8 // p) ** 2
        self.embed = nn.Linear(p * p, dim)
        self.pos = nn.Parameter(torch.randn(self.n, dim) * 0.02)
        self.enc = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.0, batch_first=True), 2)
        self.mask_token = nn.Parameter(torch.zeros(dim))
        self.dec_pos = nn.Parameter(torch.randn(self.n, dim) * 0.02)
        self.dec = nn.TransformerEncoder(nn.TransformerEncoderLayer(dim, 4, 2 * dim, dropout=0.0, batch_first=True), 1)
        self.out = nn.Linear(dim, p * p)

    def forward(self, x: torch.Tensor, mask: torch.Tensor):
        """x (B, 64), mask (B, n) bool with the SAME number of True per row. Returns (predicted patches (B, n, p*p),
        target patches (B, n, p*p), loss on the masked patches)."""
        patches = patchify(x, self.p)
        B, n, _ = patches.shape
        keep = ~mask
        k = int(keep[0].sum())
        tokens = self.embed(patches) + self.pos
        visible = tokens[keep].view(B, k, -1)                       # the encoder sees only these
        enc = self.enc(visible)
        full = self.mask_token.expand(B, n, -1).clone()
        full[keep] = enc.reshape(-1, enc.shape[-1])
        pred = self.out(self.dec(full + self.dec_pos))
        loss = ((pred - patches) ** 2).mean(-1)[mask].mean()
        return pred, patches, loss


def train_mae(X: np.ndarray, epochs: int = 40, batch: int = 64, mask_ratio: float = 0.75, lr: float = 2e-3, seed: int = 0):
    """Train a TinyMAE on unlabeled digits. Returns (model, per-epoch mean masked loss)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = TinyMAE()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    Xt = torch.as_tensor(X, dtype=torch.float32)
    history = []
    for _ in range(epochs):
        tot, nb = 0.0, 0
        for idx in torch.randperm(len(Xt), generator=gen).split(batch):
            x = Xt[idx]
            mask = random_patch_mask(model.n, mask_ratio, gen, len(x))
            _, _, loss = model(x, mask)
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot, nb = tot + loss.item(), nb + 1
        history.append(tot / nb)
    return model, history


@torch.no_grad()
def mae_features(model: TinyMAE, X: np.ndarray) -> np.ndarray:
    """Mean of the encoder's tokens when ALL patches are visible: a 48-dimensional representation per image."""
    x = torch.as_tensor(X, dtype=torch.float32)
    tokens = model.embed(patchify(x, model.p)) + model.pos
    return model.enc(tokens).mean(1).numpy()
