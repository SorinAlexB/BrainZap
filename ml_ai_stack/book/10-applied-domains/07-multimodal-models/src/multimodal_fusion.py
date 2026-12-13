"""Multimodal models from scratch (chapter 10.7): fusion, contrastive alignment, and VLM blocks.

Everything is synthetic and tiny. Three groups of code:
1. Fusion demo data (`make_xor_modalities`): a label that depends on both modalities jointly.
2. Contrastive image-text alignment: paired features from a shared latent, encoders, InfoNCE
   and sigmoid (SigLIP-style) losses, retrieval and zero-shot evaluation.
3. Vision-language building blocks: projector, gated cross-attention, query resampler, and a
   tiny prefix-style VLM trained on a toy "which colour is patch k?" task.
"""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------- 1. fusion demo data

def make_xor_modalities(n: int, seed: int, dim: int = 6, noise: float = 0.3) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Two modalities that are each useless alone. Returns (image_feats, text_feats, label).

    Image features are s1 * u + noise and text features are s2 * v + noise for random signs
    s1, s2 and fixed directions u, v. The label is 1 when the signs agree. Either modality alone
    has no information about the label; together they determine it.
    """
    dirs = np.random.default_rng(5)                      # u and v are the same in every split
    u, v = dirs.standard_normal(dim), dirs.standard_normal(dim)
    rng = np.random.default_rng(seed)
    s1, s2 = rng.choice([-1.0, 1.0], n), rng.choice([-1.0, 1.0], n)
    img = s1[:, None] * u + noise * rng.standard_normal((n, dim))
    txt = s2[:, None] * v + noise * rng.standard_normal((n, dim))
    return img, txt, (s1 == s2).astype(int)


# ---------------------------------------------------------------- 2. contrastive alignment

def make_paired(n: int, seed: int, latent: int = 8, d_img: int = 32, d_txt: int = 24, noise: float = 0.3,
                z: np.ndarray | None = None, maps_seed: int = 123) -> tuple[torch.Tensor, torch.Tensor, np.ndarray]:
    """Paired 'image' and 'text' features generated from one shared latent z (n, latent).

    image = z A + noise, text = tanh(z B) + noise. The maps A, B are fixed by `maps_seed`, so the
    same world generates train and test data. Returns (image, text, z).
    """
    maps = np.random.default_rng(maps_seed)
    a, b = maps.standard_normal((latent, d_img)), maps.standard_normal((latent, d_txt))
    rng = np.random.default_rng(seed)
    drawn = rng.standard_normal((n, latent))               # always drawn, so the noise stream does not depend on z
    z = drawn if z is None else z
    img = z @ a + noise * rng.standard_normal((len(z), d_img))
    txt = np.tanh(z @ b) + noise * rng.standard_normal((len(z), d_txt))
    return torch.tensor(img, dtype=torch.float32), torch.tensor(txt, dtype=torch.float32), z


def info_nce(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: torch.Tensor | float) -> torch.Tensor:
    """Symmetric InfoNCE (CLIP) loss for N matched pairs, written with an explicit log-sum-exp.

    s_ij = scale * cos(image_i, text_j). Row loss i: -s_ii + log sum_j exp(s_ij) (pick the right text
    among N); column loss j: -s_jj + log sum_i exp(s_ij) (pick the right image). The result is the
    average of the two directions.
    """
    img, txt = F.normalize(image_emb, dim=-1), F.normalize(text_emb, dim=-1)
    s = logit_scale * img @ txt.T
    diag = s.diagonal()
    rows = torch.logsumexp(s, dim=1) - diag
    cols = torch.logsumexp(s, dim=0) - diag
    return (rows.mean() + cols.mean()) / 2


def info_nce_reference(image_emb: np.ndarray, text_emb: np.ndarray, scale: float) -> float:
    """The same loss in float64 NumPy, via softmax probabilities: -mean log p(match) in both directions."""
    img = image_emb / np.linalg.norm(image_emb, axis=1, keepdims=True)
    txt = text_emb / np.linalg.norm(text_emb, axis=1, keepdims=True)
    s = scale * img.astype(np.float64) @ txt.T.astype(np.float64)

    def softmax(m):
        e = np.exp(m - m.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p_text_given_image = softmax(s)           # row i: distribution over texts
    p_image_given_text = softmax(s.T)         # row j: distribution over images
    n = len(s)
    return float((-np.log(np.diag(p_text_given_image)).mean() - np.log(np.diag(p_image_given_text)).mean()) / 2 if n else 0.0)


def sigmoid_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, t: torch.Tensor | float, b: torch.Tensor | float) -> torch.Tensor:
    """Pairwise sigmoid loss of SigLIP: -(1/N) sum_ij log sigmoid(z_ij (t cos_ij + b)), z_ii = +1, else -1."""
    img, txt = F.normalize(image_emb, dim=-1), F.normalize(text_emb, dim=-1)
    logits = t * img @ txt.T + b
    sign = 2 * torch.eye(len(img)) - 1
    return -F.logsigmoid(sign * logits).sum() / len(img)


class Encoder(nn.Module):
    """A small MLP encoder: input features -> embedding."""

    def __init__(self, d_in: int, d_hidden: int = 64, d_out: int = 16):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_in, d_hidden), nn.GELU(), nn.Linear(d_hidden, d_out))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class TwoTower(nn.Module):
    """Image encoder, text encoder, and a learnable temperature stored as log(scale), as in CLIP."""

    def __init__(self, d_img: int = 32, d_txt: int = 24, d_out: int = 16, init_scale: float = 10.0):
        super().__init__()
        self.image = Encoder(d_img, d_out=d_out)
        self.text = Encoder(d_txt, d_out=d_out)
        self.log_scale = nn.Parameter(torch.tensor(math.log(init_scale)))

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)


def train_two_tower(model: TwoTower, img: torch.Tensor, txt: torch.Tensor, steps: int = 300, batch: int = 64,
                    lr: float = 0.01, seed: int = 0) -> list[float]:
    """Mini-batch InfoNCE training; the other pairs of the batch are the negatives."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        idx = torch.randperm(len(img), generator=g)[:batch]
        loss = info_nce(model.image(img[idx]), model.text(txt[idx]), model.scale())
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def recall_at_1(image_emb: torch.Tensor, text_emb: torch.Tensor) -> tuple[float, float]:
    """(image->text, text->image) retrieval accuracy: is the matching item the top cosine match?"""
    sim = F.normalize(image_emb, dim=-1) @ F.normalize(text_emb, dim=-1).T
    target = torch.arange(len(sim))
    return (sim.argmax(1) == target).float().mean().item(), (sim.argmax(0) == target).float().mean().item()


# ---------------------------------------------------------------- 3. vision-language building blocks

class Projector(nn.Module):
    """Maps vision-encoder features to the language model's embedding size (LLaVA-style, a small MLP)."""

    def __init__(self, d_vision: int, d_model: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(d_vision, d_model), nn.GELU(), nn.Linear(d_model, d_model))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class GatedCrossAttention(nn.Module):
    """Flamingo-style layer: x + tanh(gate) * CrossAttention(x -> image tokens). The gate starts at 0,
    so at initialisation the layer is the identity and a pretrained language model is undisturbed."""

    def __init__(self, d_model: int, n_heads: int = 4):
        super().__init__()
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm = nn.LayerNorm(d_model)
        self.gate = nn.Parameter(torch.zeros(()))

    def forward(self, x: torch.Tensor, image_tokens: torch.Tensor) -> torch.Tensor:
        out, _ = self.attn(self.norm(x), image_tokens, image_tokens, need_weights=False)
        return x + torch.tanh(self.gate) * out


class QueryResampler(nn.Module):
    """K learned query vectors cross-attend to any number of image tokens and return exactly K tokens
    (the idea behind the Perceiver Resampler of Flamingo and the Q-Former of BLIP-2)."""

    def __init__(self, d_model: int, n_queries: int = 4, n_heads: int = 4):
        super().__init__()
        self.queries = nn.Parameter(torch.randn(n_queries, d_model) * 0.02)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)

    def forward(self, image_tokens: torch.Tensor) -> torch.Tensor:
        q = self.queries.expand(image_tokens.shape[0], -1, -1)
        return self.attn(q, image_tokens, image_tokens, need_weights=False)[0]


N_PATCHES, N_COLOURS, D_PATCH = 4, 6, 8


def make_patch_task(n: int, seed: int, noise: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """A 2x2 'image' as 4 patch feature vectors: each patch has one of 6 colours, encoded as a fixed random
    direction plus noise. The question picks a patch k (0-3); the answer is that patch's colour (0-5).
    Returns (patches (n, 4, 8), question (n,), answer (n,))."""
    protos = torch.tensor(np.random.default_rng(7).standard_normal((N_COLOURS, D_PATCH)), dtype=torch.float32)
    g = torch.Generator().manual_seed(seed)
    colours = torch.randint(N_COLOURS, (n, N_PATCHES), generator=g)
    patches = protos[colours] + noise * torch.randn(n, N_PATCHES, D_PATCH, generator=g)
    question = torch.randint(N_PATCHES, (n,), generator=g)
    return patches, question, colours[torch.arange(n), question]


class PrefixVLM(nn.Module):
    """Image patches -> projector -> tokens placed in front of the text tokens of a small Transformer;
    the answer is read from the last position. This is the LLaVA recipe at toy size.

    `use_position=False` removes the learned position embeddings, which makes the model a bag of tokens.
    """

    def __init__(self, d_model: int = 32, n_layers: int = 2, n_heads: int = 4, use_position: bool = True):
        super().__init__()
        self.projector = Projector(D_PATCH, d_model)
        self.question = nn.Embedding(N_PATCHES, d_model)
        self.pos = nn.Parameter(torch.randn(N_PATCHES + 1, d_model) * 0.02) if use_position else None
        layer = nn.TransformerEncoderLayer(d_model, n_heads, 4 * d_model, dropout=0.0, batch_first=True, norm_first=True)
        self.body = nn.TransformerEncoder(layer, n_layers, enable_nested_tensor=False)
        self.head = nn.Linear(d_model, N_COLOURS)

    def forward(self, patches: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
        tokens = torch.cat([self.projector(patches), self.question(question)[:, None]], dim=1)
        if self.pos is not None:
            tokens = tokens + self.pos
        return self.head(self.body(tokens)[:, -1])


class CrossAttentionVLM(nn.Module):
    """The question token reads the patches through a GatedCrossAttention layer instead of having them in its sequence."""

    def __init__(self, d_model: int = 32, n_heads: int = 4):
        super().__init__()
        self.projector = Projector(D_PATCH, d_model)
        self.pos = nn.Parameter(torch.randn(N_PATCHES, d_model) * 0.02)
        self.question = nn.Embedding(N_PATCHES, d_model)
        self.cross = GatedCrossAttention(d_model, n_heads)
        self.mlp = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Linear(2 * d_model, N_COLOURS))

    def forward(self, patches: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
        img = self.projector(patches) + self.pos
        h = self.cross(self.question(question)[:, None], img)
        return self.mlp(h[:, 0])


class PooledBaseline(nn.Module):
    """Late fusion: average the patch features (spatial layout lost), concatenate the question embedding, MLP."""

    def __init__(self, d_model: int = 32):
        super().__init__()
        self.question = nn.Embedding(N_PATCHES, d_model)
        self.net = nn.Sequential(nn.Linear(D_PATCH + d_model, 64), nn.GELU(), nn.Linear(64, N_COLOURS))

    def forward(self, patches: torch.Tensor, question: torch.Tensor) -> torch.Tensor:
        return self.net(torch.cat([patches.mean(1), self.question(question)], dim=-1))


def train_patch_model(model: nn.Module, steps: int = 400, lr: float = 0.003, batch: int = 128, seed: int = 0) -> list[float]:
    """Train on fresh random batches of the patch task with cross-entropy."""
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for step in range(steps):
        patches, question, answer = make_patch_task(batch, seed * 100003 + step)
        loss = F.cross_entropy(model(patches, question), answer)
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return losses


def patch_accuracy(model: nn.Module, n: int = 2000, seed: int = 999_999) -> float:
    patches, question, answer = make_patch_task(n, seed)
    with torch.no_grad():
        return (model(patches, question).argmax(1) == answer).float().mean().item()
