"""Vision Transformer pieces and a CLIP-style contrastive model, from scratch (chapter 10.3)."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn


# ---------------------------------------------------------------- ViT
def patchify(images: torch.Tensor, patch: int) -> torch.Tensor:
    """(N, C, H, W) -> (N, (H/p)*(W/p), C*p*p): non-overlapping patches in row-major order.

    Each patch is flattened channel first, then row, then column, which is the
    same order as a Conv2d weight of shape (D, C, p, p) flattened.
    """
    n, c, h, w = images.shape
    if h % patch or w % patch:
        raise ValueError("image size must be divisible by the patch size")
    x = images.reshape(n, c, h // patch, patch, w // patch, patch)
    x = x.permute(0, 2, 4, 1, 3, 5)                 # N, rows, cols, C, p, p
    return x.reshape(n, (h // patch) * (w // patch), c * patch * patch)


class PatchEmbedding(nn.Module):
    """Linear projection of flattened patches to dimension `dim`."""

    def __init__(self, in_channels: int, patch: int, dim: int):
        super().__init__()
        self.patch = patch
        self.proj = nn.Linear(in_channels * patch * patch, dim)

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.proj(patchify(images, self.patch))


class TinyViT(nn.Module):
    """ViT: patch embedding, [CLS] token, learned position embeddings, pre-norm encoder, head on [CLS]."""

    def __init__(self, image_size: int = 8, patch: int = 2, in_channels: int = 1,
                 dim: int = 32, depth: int = 2, heads: int = 4, n_classes: int = 10):
        super().__init__()
        n_patches = (image_size // patch) ** 2
        self.embed = PatchEmbedding(in_channels, patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n_patches + 1, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=0.0,
                                           activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head = nn.Linear(dim, n_classes)

    def features(self, images: torch.Tensor) -> torch.Tensor:
        tokens = self.embed(images)                                 # (N, P, D)
        cls = self.cls.expand(len(images), -1, -1)
        x = torch.cat([cls, tokens], dim=1) + self.pos              # (N, P + 1, D)
        return self.norm(self.encoder(x)[:, 0])                     # the [CLS] output

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(images))


# ---------------------------------------------------------------- CLIP loss
def clip_loss(image_emb: torch.Tensor, text_emb: torch.Tensor, logit_scale: torch.Tensor | float) -> torch.Tensor:
    """Symmetric InfoNCE loss of CLIP for a batch of N matching (image, text) pairs.

    Embeddings are L2-normalised, logits[i, j] = scale * cos(image_i, text_j),
    and the loss averages cross-entropy over rows (image -> text) and over
    columns (text -> image), with the matching pair i = j as the target.
    """
    img = F.normalize(image_emb, dim=-1)
    txt = F.normalize(text_emb, dim=-1)
    logits = logit_scale * img @ txt.T
    target = torch.arange(len(img))
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def clip_loss_reference(image_emb: np.ndarray, text_emb: np.ndarray, scale: float) -> float:
    """The same loss with explicit loops and a hand-written log-sum-exp (an independent check)."""
    def unit(v):
        norm = math.sqrt(sum(x * x for x in v))
        return [x / norm for x in v]

    imgs = [unit(list(map(float, r))) for r in image_emb]
    txts = [unit(list(map(float, r))) for r in text_emb]
    n = len(imgs)
    s = [[scale * sum(a * b for a, b in zip(imgs[i], txts[j])) for j in range(n)] for i in range(n)]

    def logsumexp(vals):
        m = max(vals)
        return m + math.log(sum(math.exp(v - m) for v in vals))

    i2t = sum(logsumexp(s[i]) - s[i][i] for i in range(n)) / n
    t2i = sum(logsumexp([s[i][j] for i in range(n)]) - s[j][j] for j in range(n)) / n
    return (i2t + t2i) / 2


# ---------------------------------------------------------------- a tiny CLIP
NUMBER_WORDS = ["zero", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
TRAIN_TEMPLATES = ["a photo of the digit {w}", "a handwritten {w}", "the number {w}",
                   "{w}", "an image showing {d}", "digit {d}"]
TEST_TEMPLATE = "a picture of a {w}"     # never seen during training


def build_vocab() -> dict[str, int]:
    """Word -> id for every word the templates can produce. Id 0 is padding."""
    words = set(NUMBER_WORDS) | {str(d) for d in range(10)}
    for t in TRAIN_TEMPLATES + [TEST_TEMPLATE]:
        words |= {w for w in t.split() if not w.startswith("{")}
    return {w: i + 1 for i, w in enumerate(sorted(words))}


def caption(label: int, template: str) -> str:
    """Fill a template with a digit's word and numeral."""
    return template.format(w=NUMBER_WORDS[label], d=label)


def encode_text(texts: list[str], vocab: dict[str, int], length: int = 6) -> torch.Tensor:
    """Token ids, padded with 0 to `length`."""
    out = torch.zeros(len(texts), length, dtype=torch.int64)
    for i, t in enumerate(texts):
        ids = [vocab[w] for w in t.split()][:length]
        out[i, :len(ids)] = torch.tensor(ids)
    return out


class TextEncoder(nn.Module):
    """Mean of word embeddings (ignoring padding) followed by an MLP."""

    def __init__(self, vocab_size: int, dim: int = 32, out_dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(vocab_size + 1, dim, padding_idx=0)
        self.mlp = nn.Sequential(nn.Linear(dim, dim), nn.ReLU(), nn.Linear(dim, out_dim))

    def forward(self, ids: torch.Tensor) -> torch.Tensor:
        mask = (ids > 0).float().unsqueeze(-1)
        mean = (self.emb(ids) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return self.mlp(mean)


class TinyCLIP(nn.Module):
    """An image encoder (TinyViT features + projection), a text encoder, and a learnable temperature."""

    def __init__(self, vocab_size: int, out_dim: int = 16):
        super().__init__()
        self.vit = TinyViT(dim=32, depth=2, heads=4)
        self.img_proj = nn.Linear(32, out_dim)
        self.text = TextEncoder(vocab_size, out_dim=out_dim)
        self.log_scale = nn.Parameter(torch.tensor(math.log(1 / 0.07)))   # CLIP's initial temperature

    def encode_image(self, images: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.img_proj(self.vit.features(images)), dim=-1)

    def encode_text(self, ids: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.text(ids), dim=-1)

    def scale(self) -> torch.Tensor:
        return self.log_scale.exp().clamp(max=100.0)     # CLIP clips the scale at 100


def train_clip(model: TinyCLIP, images: torch.Tensor, labels: torch.Tensor, vocab: dict[str, int],
               epochs: int = 20, batch_size: int = 64, lr: float = 3e-3, seed: int = 0) -> list[float]:
    """Contrastive training: each image is paired with a caption from a random training template."""
    gen = torch.Generator().manual_seed(seed)
    rng = np.random.default_rng(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(images), generator=gen)
        tot = 0.0
        for s in range(0, len(images), batch_size):
            idx = perm[s:s + batch_size]
            texts = [caption(int(labels[i]), TRAIN_TEMPLATES[rng.integers(len(TRAIN_TEMPLATES))])
                     for i in idx]
            img = model.encode_image(images[idx])
            txt = model.encode_text(encode_text(texts, vocab))
            loss = clip_loss(img, txt, model.scale())
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(images))
    return hist


@torch.no_grad()
def zero_shot_predict(model: TinyCLIP, images: torch.Tensor, vocab: dict[str, int],
                      template: str = TEST_TEMPLATE) -> torch.Tensor:
    """Classify images by the most similar class prompt, with no classifier training."""
    prompts = [caption(c, template) for c in range(10)]
    txt = model.encode_text(encode_text(prompts, vocab))
    return (model.encode_image(images) @ txt.T).argmax(dim=1)


def train_classifier(model: nn.Module, x: torch.Tensor, y: torch.Tensor, epochs: int = 20,
                     lr: float = 3e-3, batch_size: int = 64, seed: int = 0) -> list[float]:
    """Plain supervised cross-entropy training (for the ViT classifier)."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = []
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        tot = 0.0
        for s in range(0, len(x), batch_size):
            idx = perm[s:s + batch_size]
            loss = F.cross_entropy(model(x[idx]), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += loss.item() * len(idx)
        hist.append(tot / len(x))
    return hist
