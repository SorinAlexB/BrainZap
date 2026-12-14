"""4-bit NormalFloat (NF4) block quantization, uniform int4 blocks and double quantization (chapter 12.18).

NF4 (Dettmers et al. 2023, QLoRA): 16 levels placed at quantiles of N(0, 1) and rescaled to [-1, 1], so that
each level is equally likely to be used by normally distributed weights. Weights are cut into blocks of 64, each
block divided by its absmax, and every scaled value is replaced by the nearest level. Double quantization then
stores the float32 block scales themselves in 8 bits.
"""
from __future__ import annotations

import torch

_NORMAL = torch.distributions.Normal(0.0, 1.0)


def nf4_levels(offset: float = 0.9677083) -> torch.Tensor:
    """Sixteen sorted levels in [-1, 1]: 7 negative, an exact 0, 8 positive (as in bitsandbytes).

    The positive side takes 8 quantiles between `offset` and 0.5 and the negative side 7, which is what makes an exact
    zero possible; the 7 negative levels mirror the 7 largest positive ones, and the 8th positive level is the one
    that has no mirror. `offset` is the quantile used for the extreme levels (the tails are cut at it)."""
    pos = _NORMAL.icdf(torch.linspace(offset, 0.5, 9, dtype=torch.float64)[:-1])        # 8 values, largest first
    neg = -_NORMAL.icdf(torch.linspace(offset, 0.5, 8, dtype=torch.float64)[:-1])       # 7 values
    levels = torch.cat([neg, torch.zeros(1, dtype=torch.float64), pos.flip(0)]).sort().values
    return (levels / levels.abs().max()).float()


def int4_levels() -> torch.Tensor:
    """Uniform signed int4 levels -7..7 over [-1, 1] (15 used; the code -8 is left unused, as in symmetric absmax)."""
    return torch.arange(-7, 8, dtype=torch.float32) / 7


def _blocks(w: torch.Tensor, block: int) -> tuple[torch.Tensor, int]:
    flat = w.reshape(-1)
    pad = (-flat.numel()) % block
    if pad:
        flat = torch.cat([flat, flat.new_zeros(pad)])
    return flat.view(-1, block), pad


def quantize_blockwise(w: torch.Tensor, levels: torch.Tensor, block: int = 64):
    """Absmax scale per block, then nearest level. Returns (codes uint8, absmax per block, padding)."""
    blocks, pad = _blocks(w.float(), block)
    absmax = blocks.abs().amax(dim=1).clamp(min=1e-12)
    scaled = blocks / absmax[:, None]
    codes = (scaled[..., None] - levels).abs().argmin(dim=-1).to(torch.uint8)
    return codes, absmax, pad


def dequantize_blockwise(codes, absmax, levels, shape, pad: int = 0) -> torch.Tensor:
    flat = (levels[codes.long()] * absmax[:, None]).reshape(-1)
    return (flat[:flat.numel() - pad] if pad else flat).reshape(shape)


def quantize_dequantize(w: torch.Tensor, levels: torch.Tensor, block: int = 64, double: bool = False,
                        block2: int = 256) -> torch.Tensor:
    codes, absmax, pad = quantize_blockwise(w, levels, block)
    if double:
        absmax = double_dequantize(*double_quantize(absmax, block2))
    return dequantize_blockwise(codes, absmax, levels, w.shape, pad)


def double_quantize(absmax: torch.Tensor, block2: int = 256):
    """8-bit quantization of the block scales: subtract their mean (they are all positive), then absmax int8
    in groups of `block2`. Returns (int8 codes, float32 scale per group, mean, original length)."""
    mean = absmax.mean()
    centred = absmax - mean
    blocks, pad = _blocks(centred, block2)
    scale = blocks.abs().amax(dim=1).clamp(min=1e-12) / 127
    codes = torch.round(blocks / scale[:, None]).clamp(-127, 127).to(torch.int8)
    return codes, scale, mean, absmax.numel()


def double_dequantize(codes, scale, mean, n: int) -> torch.Tensor:
    return ((codes.float() * scale[:, None]).reshape(-1) + mean)[:n]


def bits_per_weight(block: int = 64, double: bool = False, block2: int = 256) -> float:
    """Storage per weight: 4 bits of code plus the amortised scale (32 bits per block, or 8 bits plus
    32 bits per second-level block of `block2` blocks)."""
    if not double:
        return 4 + 32 / block
    return 4 + 8 / block + 32 / (block * block2)


def mse(a: torch.Tensor, b: torch.Tensor) -> float:
    return float(((a - b) ** 2).mean())
