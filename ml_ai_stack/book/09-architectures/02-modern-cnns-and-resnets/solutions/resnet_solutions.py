"""Reference solutions for the chapter 9.2 exercises.

Exercise 1 (stacked 3x3 vs 5x5). With C channels in and out and no bias, two 3x3 layers
have 2 * 9 * C^2 = 18 C^2 weights; one 5x5 layer has 25 C^2. Both see a 5x5 patch
(r = 1 + 2 + 2 = 5). The stack is 28% smaller and has one extra non-linearity.
"""
from __future__ import annotations

import torch
from torch import nn


def basic_vs_bottleneck_weights(channels: int = 256, width: int = 64) -> tuple[int, int]:
    """Conv weights of a two-3x3 basic block at `channels` versus a 1x1-3x3-1x1 bottleneck."""
    basic = 2 * 9 * channels * channels
    bottleneck = channels * width + 9 * width * width + width * channels
    return basic, bottleneck


@torch.no_grad()
def fold_batchnorm(conv: nn.Conv2d, bn: nn.BatchNorm2d) -> nn.Conv2d:
    """A single conv (with bias) equal to bn(conv(x)) in eval mode.

    BN computes gamma * (z - mean) / sqrt(var + eps) + beta with z = W * x + b.
    Let a = gamma / sqrt(var + eps). Then the result is (a W) * x + a (b - mean) + beta.
    """
    a = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    fused = nn.Conv2d(conv.in_channels, conv.out_channels, conv.kernel_size, conv.stride,
                      conv.padding, conv.dilation, conv.groups, bias=True,
                      dtype=conv.weight.dtype)
    fused.weight.copy_(conv.weight * a[:, None, None, None])
    b = conv.bias if conv.bias is not None else torch.zeros_like(bn.running_mean)
    fused.bias.copy_(a * (b - bn.running_mean) + bn.bias)
    return fused


def circular_gap_net(width: int = 8, seed: int = 0) -> nn.Module:
    """A fully convolutional net with circular padding and global average pooling.

    Every layer commutes with circular shifts and the average does not care about
    position, so the output is exactly invariant to torch.roll along H or W.
    """
    torch.manual_seed(seed)
    return nn.Sequential(
        nn.Conv2d(1, width, 3, padding=1, padding_mode="circular"), nn.ReLU(),
        nn.Conv2d(width, width, 3, padding=1, padding_mode="circular"), nn.ReLU(),
        nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(width, 10),
    )


def chain_jacobian_norms(depth: int, dim: int = 16, scale: float = 0.1, seed: int = 0) -> tuple[float, float]:
    """Spectral norm of d x_L / d x_0 for a linear plain chain x <- A x and a residual chain x <- x + A x.

    Each A has small entries (std scale / sqrt(dim)), as in a block that has not learned much yet.
    The plain product shrinks towards 0 with depth; the residual one stays near 1.
    """
    g = torch.Generator().manual_seed(seed)
    eye = torch.eye(dim, dtype=torch.float64)
    plain, resid = eye.clone(), eye.clone()
    for _ in range(depth):
        a = torch.randn(dim, dim, generator=g, dtype=torch.float64) * scale / dim ** 0.5
        plain = a @ plain
        resid = (eye + a) @ resid
    return torch.linalg.matrix_norm(plain, 2).item(), torch.linalg.matrix_norm(resid, 2).item()


# --- exercises 6 and 7 (squeeze-and-excitation overhead, reversible rounding error) ---

def se_overhead_fraction(channels: int, reduction: int) -> float:
    """Extra parameters of one SE block divided by the parameters of the basic block it is added to.

    SE has Linear(C, C/r) and Linear(C/r, C), each with a bias: 2 C^2 / r + C / r + C weights. A BasicBlock(C, C)
    has two bias-free 3x3 convolutions (18 C^2) and two batch norms (4 C): 18 C^2 + 4 C.
    """
    mid = channels // reduction
    se = channels * mid + mid + mid * channels + channels
    block = 18 * channels ** 2 + 4 * channels
    return se / block


def rev_inverse_error(n_blocks: int, dtype: torch.dtype = torch.float32, seed: int = 0) -> float:
    """Largest absolute error when n_blocks stacked RevBlock(8) are inverted back to the input.

    Each inverse subtracts a value that the forward pass added, so every block contributes one rounding error of
    size about eps * |activation|; the errors of successive blocks add, so float32 loses digits with depth while
    float64 stays near 1e-15.
    """
    from revnet import RevBlock

    torch.manual_seed(seed)
    blocks = [RevBlock(8).to(dtype) for _ in range(n_blocks)]
    x = torch.randn(4, 8, 6, 6, dtype=dtype)
    with torch.no_grad():
        y = x
        for b in blocks:
            y = b(y)
        for b in reversed(blocks):
            y = b.inverse(y)
    return (y - x).abs().max().item()
