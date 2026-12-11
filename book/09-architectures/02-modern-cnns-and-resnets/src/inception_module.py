"""The Inception module of GoogLeNet (Szegedy et al. 2015) with its parameter formula (chapter 9.2)."""
from __future__ import annotations

import torch
from torch import nn


class InceptionModule(nn.Module):
    """Four parallel branches on the same input, concatenated along the channel axis:

    1) 1x1 conv -> c1
    2) 1x1 conv (reduce to r3) -> 3x3 conv -> c3
    3) 1x1 conv (reduce to r5) -> 5x5 conv -> c5
    4) 3x3 max-pool (stride 1) -> 1x1 conv -> cp
    Output channels c1 + c3 + c5 + cp, same height and width as the input. Every conv has a bias and a ReLU.
    """

    def __init__(self, c_in: int, c1: int, r3: int, c3: int, r5: int, c5: int, cp: int) -> None:
        super().__init__()
        self.b1 = nn.Sequential(nn.Conv2d(c_in, c1, 1), nn.ReLU())
        self.b2 = nn.Sequential(nn.Conv2d(c_in, r3, 1), nn.ReLU(), nn.Conv2d(r3, c3, 3, padding=1), nn.ReLU())
        self.b3 = nn.Sequential(nn.Conv2d(c_in, r5, 1), nn.ReLU(), nn.Conv2d(r5, c5, 5, padding=2), nn.ReLU())
        self.b4 = nn.Sequential(nn.MaxPool2d(3, stride=1, padding=1), nn.Conv2d(c_in, cp, 1), nn.ReLU())
        self.c_out = c1 + c3 + c5 + cp

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([self.b1(x), self.b2(x), self.b3(x), self.b4(x)], dim=1)


def conv_params(c_in: int, c_out: int, k: int, bias: bool = True) -> int:
    return c_in * c_out * k * k + (c_out if bias else 0)


def inception_params(c_in: int, c1: int, r3: int, c3: int, r5: int, c5: int, cp: int) -> int:
    """Parameter count by formula: the sum over the convolutions of c_in * c_out * k^2 + c_out."""
    return (conv_params(c_in, c1, 1) + conv_params(c_in, r3, 1) + conv_params(r3, c3, 3)
            + conv_params(c_in, r5, 1) + conv_params(r5, c5, 5) + conv_params(c_in, cp, 1))


def inception_macs(c_in: int, c1: int, r3: int, c3: int, r5: int, c5: int, cp: int, h: int, w: int) -> int:
    """Multiply-accumulates of the convolutions on an h x w map (all keep the spatial size)."""
    return inception_params(c_in, c1, r3, c3, r5, c5, cp) * h * w - (c1 + r3 + c3 + r5 + c5 + cp) * h * w


def se_params(channels: int, reduction: int) -> int:
    """Parameters of one SqueezeExcite block: two linear layers with biases."""
    mid = channels // reduction
    return channels * mid + mid + mid * channels + channels
