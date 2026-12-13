"""Fully convolutional networks (chapter 10.2): a classifier's dense head becomes a convolution.

A network whose last layers are Flatten + Linear works on one input size only. The same weights,
reshaped into a convolution kernel, slide over a larger image and give a map of class scores,
one per window, in one pass.
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn


class DigitNet(nn.Module):
    """Two 3x3 convolutions (no padding, no pooling) then a dense layer: 1x8x8 -> 16x4x4 -> 10 logits."""

    def __init__(self, c1: int = 8, c2: int = 16, n_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(nn.Conv2d(1, c1, 3), nn.ReLU(), nn.Conv2d(c1, c2, 3), nn.ReLU())
        self.head = nn.Sequential(nn.Flatten(), nn.Linear(c2 * 4 * 4, n_classes))
        self.c2 = c2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x))


def to_fully_convolutional(net: DigitNet) -> nn.Sequential:
    """Same weights, convolutional form: Linear(c2*4*4 -> K) becomes Conv2d(c2 -> K, kernel 4).

    Flatten orders features as (channel, row, col), which is exactly the layout of a conv kernel
    of shape (K, c2, 4, 4), so the weight matrix only needs a reshape, not a permutation.
    """
    lin = net.head[1]
    k = lin.out_features
    conv = nn.Conv2d(net.c2, k, kernel_size=4)
    with torch.no_grad():
        conv.weight.copy_(lin.weight.view(k, net.c2, 4, 4))
        conv.bias.copy_(lin.bias)
    return nn.Sequential(net.features, conv)


def sliding_scores(net: DigitNet, image: torch.Tensor, window: int = 8) -> torch.Tensor:
    """Apply the classifier to every window x window crop (stride 1); returns (K, H-w+1, W-w+1)."""
    _, h, w = image.shape
    rows = []
    for i in range(h - window + 1):
        crops = torch.stack([image[:, i:i + window, j:j + window] for j in range(w - window + 1)])
        rows.append(net(crops))                                  # (W-w+1, K)
    return torch.stack(rows).permute(2, 0, 1)


def conv_macs(c_in: int, c_out: int, k: int, out_h: int, out_w: int) -> int:
    """Multiply-accumulates of one convolution layer (bias ignored)."""
    return c_in * c_out * k * k * out_h * out_w


def macs_per_window(net: DigitNet) -> int:
    """Multiplies the classifier spends on one 8x8 crop."""
    c1 = net.features[0].out_channels
    return conv_macs(1, c1, 3, 6, 6) + conv_macs(c1, net.c2, 3, 4, 4) + net.c2 * 16 * net.head[1].out_features


def macs_sliding(net: DigitNet, h: int, w: int, window: int = 8) -> int:
    return (h - window + 1) * (w - window + 1) * macs_per_window(net)


def macs_fcn(net: DigitNet, h: int, w: int) -> int:
    """Multiplies of the fully convolutional net on an h x w image: every layer is computed once per position."""
    c1 = net.features[0].out_channels
    k = net.head[1].out_features
    return (conv_macs(1, c1, 3, h - 2, w - 2) + conv_macs(c1, net.c2, 3, h - 4, w - 4)
            + conv_macs(net.c2, k, 4, h - 7, w - 7))


def make_canvas(digits: np.ndarray, positions: list[tuple[int, int]], size: int = 24) -> torch.Tensor:
    """Paste 8x8 digit images (values 0..1) on a blank (1, size, size) canvas at the given (row, col)."""
    canvas = torch.zeros(1, size, size)
    for d, (r, c) in zip(digits, positions):
        canvas[0, r:r + 8, c:c + 8] = torch.maximum(canvas[0, r:r + 8, c:c + 8], torch.as_tensor(d, dtype=torch.float32).view(8, 8))
    return canvas


def train_digitnet(x: np.ndarray, y: np.ndarray, epochs: int = 40, seed: int = 0) -> DigitNet:
    """Train DigitNet on (N, 64) digits scaled to 0..1."""
    torch.manual_seed(seed)
    net = DigitNet()
    xt = torch.as_tensor(x, dtype=torch.float32).view(-1, 1, 8, 8)
    yt = torch.as_tensor(y)
    opt = torch.optim.Adam(net.parameters(), lr=3e-3)
    for _ in range(epochs):
        perm = torch.randperm(len(xt))
        for i in range(0, len(xt), 64):
            b = perm[i:i + 64]
            loss = nn.functional.cross_entropy(net(xt[b]), yt[b])
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()
