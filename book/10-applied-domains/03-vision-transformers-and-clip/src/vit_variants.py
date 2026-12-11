"""Vision Transformer variants (chapter 10.3): DeiT's distillation token, PVT's spatial-reduction
attention and Swin's shifted windows. Everything works on (batch, height, width, channels) maps."""
from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from vit_clip import PatchEmbedding


# ---------------------------------------------------------------- DeiT

class DistilViT(nn.Module):
    """TinyViT with a second learned token, [DIST], next to [CLS]. Each token has its own linear head:
    [CLS] is trained on the true label, [DIST] on the teacher's hard label."""

    def __init__(self, image_size: int = 8, patch: int = 2, in_channels: int = 1, dim: int = 32,
                 depth: int = 2, heads: int = 4, n_classes: int = 10):
        super().__init__()
        n = (image_size // patch) ** 2
        self.embed = PatchEmbedding(in_channels, patch, dim)
        self.cls = nn.Parameter(torch.zeros(1, 1, dim))
        self.dist = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos = nn.Parameter(torch.randn(1, n + 2, dim) * 0.02)
        layer = nn.TransformerEncoderLayer(dim, heads, dim_feedforward=2 * dim, dropout=0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(dim)
        self.head_cls = nn.Linear(dim, n_classes)
        self.head_dist = nn.Linear(dim, n_classes)

    def forward(self, images: torch.Tensor):
        """Returns (logits from [CLS], logits from [DIST])."""
        tok = self.embed(images)
        b = len(images)
        x = torch.cat([self.cls.expand(b, -1, -1), self.dist.expand(b, -1, -1), tok], 1) + self.pos
        h = self.norm(self.encoder(x))
        return self.head_cls(h[:, 0]), self.head_dist(h[:, 1])

    @torch.no_grad()
    def predict(self, images: torch.Tensor) -> torch.Tensor:
        """DeiT's test-time rule: add the softmax outputs of the two heads."""
        a, b = self(images)
        return (a.softmax(-1) + b.softmax(-1)).argmax(-1)


def hard_distillation_loss(cls_logits: torch.Tensor, dist_logits: torch.Tensor, y: torch.Tensor,
                           teacher_logits: torch.Tensor) -> torch.Tensor:
    """0.5 * CE([CLS], true label) + 0.5 * CE([DIST], teacher's argmax)."""
    return 0.5 * F.cross_entropy(cls_logits, y) + 0.5 * F.cross_entropy(dist_logits, teacher_logits.argmax(-1))


def shift_augment(x: torch.Tensor, gen: torch.Generator, max_shift: int = 1) -> torch.Tensor:
    """Random circular shift of each batch (one shift per call), a cheap augmentation for 8x8 images."""
    dy, dx = (int(v) for v in torch.randint(-max_shift, max_shift + 1, (2,), generator=gen))
    return torch.roll(x, (dy, dx), (-2, -1))


def train_vit(model: nn.Module, x: torch.Tensor, y: torch.Tensor, teacher: nn.Module | None = None,
              epochs: int = 40, lr: float = 3e-3, batch_size: int = 32, seed: int = 0, augment: bool = True) -> nn.Module:
    """Train a DistilViT. With a teacher, the [DIST] head learns the teacher's labels on the (augmented) batch;
    without one, [DIST] is trained on the true label too, so the two models differ only in the teacher."""
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(epochs):
        perm = torch.randperm(len(x), generator=gen)
        for s in range(0, len(x), batch_size):
            idx = perm[s:s + batch_size]
            xb = shift_augment(x[idx], gen) if augment else x[idx]
            a, d = model(xb)
            if teacher is None:
                loss = 0.5 * F.cross_entropy(a, y[idx]) + 0.5 * F.cross_entropy(d, y[idx])
            else:
                with torch.no_grad():
                    t = teacher(xb)
                loss = hard_distillation_loss(a, d, y[idx], t)
            opt.zero_grad(); loss.backward(); opt.step()
    return model.eval()


class SmallCNN(nn.Module):
    """A teacher with a convolutional inductive bias: two conv layers, pooling, one linear layer."""

    def __init__(self, n_classes: int = 10):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 16, 3, padding=1), nn.ReLU(), nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                 nn.MaxPool2d(2), nn.Flatten(), nn.Linear(32 * 16, n_classes))

    def forward(self, x):
        return self.net(x)


# ---------------------------------------------------------------- PVT: spatial-reduction attention

class SRAttention(nn.Module):
    """Multi-head self-attention whose keys and values come from a spatially reduced map.

    Queries: all n = H*W tokens. Keys/values: a conv with kernel = stride = R shrinks the map to n / R^2 tokens
    (R = 1 means ordinary attention). Attention matrix: n x (n / R^2) instead of n x n."""

    def __init__(self, dim: int, heads: int, reduction: int = 1):
        super().__init__()
        self.dim, self.heads, self.r = dim, heads, reduction
        self.q = nn.Linear(dim, dim)
        self.kv = nn.Linear(dim, 2 * dim)
        self.proj = nn.Linear(dim, dim)
        if reduction > 1:
            self.sr = nn.Conv2d(dim, dim, reduction, reduction)
            self.norm = nn.LayerNorm(dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        q = self.q(x.reshape(b, h * w, c))
        mem = x
        if self.r > 1:
            mem = self.sr(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
            mem = self.norm(mem)
        k, v = self.kv(mem.reshape(b, -1, c)).chunk(2, dim=-1)
        split = lambda t: t.view(b, -1, self.heads, c // self.heads).transpose(1, 2)
        out = F.scaled_dot_product_attention(split(q), split(k), split(v))
        return self.proj(out.transpose(1, 2).reshape(b, h, w, c))


def pyramid_shapes(h: int, w: int, dims=(32, 64, 128, 256), strides=(4, 2, 2, 2)) -> list[tuple[int, int, int]]:
    """(height, width, channels) of each stage of a PVT/Swin-like backbone: resolution falls, channels grow."""
    out = []
    for d, s in zip(dims, strides):
        h, w = h // s, w // s
        out.append((h, w, d))
    return out


def attention_macs(n_q: int, n_kv: int, dim: int) -> int:
    """Multiplies of the two matrix products QK^T and (softmax) V for one layer: 2 * n_q * n_kv * dim."""
    return 2 * n_q * n_kv * dim


# ---------------------------------------------------------------- Swin: windows

def window_partition(x: torch.Tensor, m: int) -> torch.Tensor:
    """(B, H, W, C) -> (B * H/m * W/m, m, m, C): cut the map into non-overlapping m x m windows."""
    b, h, w, c = x.shape
    x = x.view(b, h // m, m, w // m, m, c)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(-1, m, m, c)


def window_reverse(windows: torch.Tensor, m: int, h: int, w: int) -> torch.Tensor:
    """Inverse of window_partition."""
    b = windows.shape[0] // ((h // m) * (w // m))
    x = windows.view(b, h // m, w // m, m, m, -1)
    return x.permute(0, 1, 3, 2, 4, 5).reshape(b, h, w, -1)


def shifted_window_mask(h: int, w: int, m: int, shift: int) -> torch.Tensor:
    """Boolean mask (n_windows, m*m, m*m), True = may attend, for windows of the map after a cyclic shift of -shift.

    After torch.roll, a window can contain cells that were far apart before the roll (the strip that wrapped
    around). Label each rolled cell with its region (3 bands per axis: the main part, the strip that wrapped
    in, and the part before it) and let two cells attend only if they carry the same label."""
    img = torch.zeros(1, h, w, 1)
    cnt = 0
    bands_h = (slice(0, -m), slice(-m, -shift), slice(-shift, None))
    bands_w = bands_h
    for sh in bands_h:
        for sw in bands_w:
            img[:, sh, sw, :] = cnt
            cnt += 1
    win = window_partition(img, m).view(-1, m * m)
    return win[:, None, :] == win[:, :, None]


class WindowAttention(nn.Module):
    """Multi-head self-attention inside m x m windows, with optional cyclic shift (Swin's W-MSA / SW-MSA)."""

    def __init__(self, dim: int, heads: int, window: int, shift: int = 0):
        super().__init__()
        self.dim, self.heads, self.m, self.shift = dim, heads, window, shift
        self.qkv = nn.Linear(dim, 3 * dim)
        self.proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, h, w, c = x.shape
        m, s = self.m, self.shift
        if s:
            x = torch.roll(x, (-s, -s), (1, 2))
        win = window_partition(x, m).view(-1, m * m, c)                       # (B*nW, m*m, C)
        q, k, v = self.qkv(win).chunk(3, dim=-1)
        split = lambda t: t.view(t.shape[0], m * m, self.heads, c // self.heads).transpose(1, 2)
        mask = None
        if s:
            nw = (h // m) * (w // m)
            mask = shifted_window_mask(h, w, m, s).repeat(b, 1, 1)[:, None]  # (B*nW, 1, m*m, m*m)
            assert mask.shape[0] == win.shape[0] and nw * b == mask.shape[0]
        out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=mask)
        out = self.proj(out.transpose(1, 2).reshape(-1, m * m, c)).view(-1, m, m, c)
        x = window_reverse(out, m, h, w)
        if s:
            x = torch.roll(x, (s, s), (1, 2))
        return x


def full_attention_with_mask(x: torch.Tensor, qkv: nn.Linear, proj: nn.Linear, heads: int, allowed: torch.Tensor) -> torch.Tensor:
    """Reference: ordinary attention over all H*W tokens with an (n, n) boolean mask of allowed pairs."""
    b, h, w, c = x.shape
    q, k, v = qkv(x.reshape(b, h * w, c)).chunk(3, dim=-1)
    split = lambda t: t.view(b, h * w, heads, c // heads).transpose(1, 2)
    out = F.scaled_dot_product_attention(split(q), split(k), split(v), attn_mask=allowed)
    return proj(out.transpose(1, 2).reshape(b, h, w, c))


def window_allowed_matrix(h: int, w: int, m: int, shift: int = 0) -> torch.Tensor:
    """(n, n) boolean matrix, in original token order, of the pairs that window attention lets interact.

    Written from the definition and independent of shifted_window_mask: after a cyclic shift by `shift`, original
    row i lands on row (i - shift) mod h, so it sits in window row ((i - shift) mod h) // m, and it has *wrapped*
    when i < shift. Two tokens may attend iff they are in the same window and, on each axis, have the same wrapped flag."""
    def key(n):
        i = torch.arange(n)
        return ((i - shift) % n) // m, i < shift
    (wr, fr), (wc, fc) = key(h), key(w)
    rows = torch.stack([wr, fr.long()], 1)                     # (h, 2)
    cols = torch.stack([wc, fc.long()], 1)
    lab = torch.cat([rows[:, None, :].expand(h, w, 2), cols[None, :, :].expand(h, w, 2)], -1).reshape(h * w, 4)
    return (lab[:, None, :] == lab[None, :, :]).all(-1)


def patch_merging(x: torch.Tensor, reduction: nn.Linear) -> torch.Tensor:
    """Swin's downsampling: concatenate each 2x2 group of neighbours (4C channels), then a linear map to 2C."""
    x0, x1 = x[:, 0::2, 0::2], x[:, 1::2, 0::2]
    x2, x3 = x[:, 0::2, 1::2], x[:, 1::2, 1::2]
    return reduction(torch.cat([x0, x1, x2, x3], dim=-1))


def swin_macs(h: int, w: int, dim: int, m: int | None = None) -> int:
    """Multiplies of one attention layer on an h x w map: four dim x dim projections per token (q, k, v, output)
    plus the attention matrices. m = None is global attention (n^2 pairs); otherwise windows of m x m (n * m^2 pairs)."""
    n = h * w
    pairs = n * n if m is None else n * m * m
    return 4 * n * dim * dim + 2 * pairs * dim
