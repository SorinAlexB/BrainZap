"""Ternary (1.58-bit) weights in the style of BitNet b1.58 (chapter 12.18, Step 9).

Each weight matrix W is replaced by gamma * clip(round(W / gamma), -1, 1), where gamma = mean(|W|)
("absmean" scaling): every entry becomes -gamma, 0 or +gamma.
"""
from __future__ import annotations

import copy
import math

import torch
import torch.nn as nn

from infer_opt import CachedGPT


def ternary_quantize(w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (codes in {-1, 0, 1}, scale gamma = mean |w|)."""
    gamma = w.abs().mean().clamp(min=1e-8)
    return torch.clamp(torch.round(w / gamma), -1, 1), gamma


def ternary_dequantize(w: torch.Tensor) -> torch.Tensor:
    codes, gamma = ternary_quantize(w)
    return codes * gamma


BITS_PER_TERNARY_WEIGHT = math.log2(3)


def _block_matrices(model: nn.Module):
    """The 2-D weights inside the transformer blocks (attention and MLP); embeddings stay in full precision."""
    return [(n, p) for n, p in model.named_parameters() if n.startswith("blocks.") and p.dim() == 2]


def ternarize_model(model: CachedGPT) -> tuple[CachedGPT, float]:
    """Copy with every block matrix ternarised after training. Returns (copy, fraction of zero weights)."""
    out = copy.deepcopy(model)
    zeros = total = 0
    with torch.no_grad():
        for _, p in _block_matrices(out):
            codes, gamma = ternary_quantize(p)
            p.copy_(codes * gamma)
            zeros += int((codes == 0).sum())
            total += codes.numel()
    return out, zeros / total


def ste(w: torch.Tensor) -> torch.Tensor:
    """Ternary value in the forward pass, identity gradient in the backward pass (straight-through estimator)."""
    return w + (ternary_dequantize(w) - w).detach()


def ternary_qat(model: CachedGPT, data: torch.Tensor, steps: int, lr: float = 1e-3, batch_size: int = 32,
                seed: int = 0) -> CachedGPT:
    """Quantization-aware training: keep full-precision master weights, run the forward pass with ternary ones.

    Returns a copy whose block matrices are ternarised at the end (what would be deployed).
    """
    from torch.func import functional_call
    qat = copy.deepcopy(model)
    names = {n for n, _ in _block_matrices(qat)}
    gen = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(qat.parameters(), lr=lr)
    T = qat.cfg.context_length
    for _ in range(steps):
        ix = torch.randint(len(data) - T - 1, (batch_size,), generator=gen)
        x = torch.stack([data[i:i + T] for i in ix])
        y = torch.stack([data[i + 1:i + T + 1] for i in ix])
        params = {n: (ste(p) if n in names else p) for n, p in qat.named_parameters()}
        logits, _ = functional_call(qat, params, (x,))
        loss = nn.functional.cross_entropy(logits.flatten(0, 1), y.flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    final, _ = ternarize_model(qat)
    return final
