"""A reversible residual block (Gomez et al. 2017): inputs are recomputed from outputs, so backprop need not
store the block's activations (chapter 9.2)."""
from __future__ import annotations

import torch
from torch import nn


def _make_f(channels: int) -> nn.Module:
    return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1), nn.ReLU(), nn.Conv2d(channels, channels, 3, padding=1))


class RevBlock(nn.Module):
    """Split the channels into halves (x1, x2):  y1 = x1 + F(x2),  y2 = x2 + G(y1).

    Inverse: x2 = y2 - G(y1), x1 = y1 - F(x2). F and G are arbitrary (they need not be invertible).
    `forward` is ordinary autograd; `forward_reversible` runs the same arithmetic but stores only the outputs and
    recomputes the inputs and the inner activations during backward.
    """

    def __init__(self, channels: int) -> None:
        super().__init__()
        assert channels % 2 == 0
        self.F, self.G = _make_f(channels // 2), _make_f(channels // 2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=1)
        y1 = x1 + self.F(x2)
        y2 = x2 + self.G(y1)
        return torch.cat([y1, y2], dim=1)

    def inverse(self, y: torch.Tensor) -> torch.Tensor:
        y1, y2 = y.chunk(2, dim=1)
        x2 = y2 - self.G(y1)
        x1 = y1 - self.F(x2)
        return torch.cat([x1, x2], dim=1)

    def forward_reversible(self, x: torch.Tensor) -> torch.Tensor:
        return reversible_forward([self], x)


def reversible_forward(blocks, x: torch.Tensor) -> torch.Tensor:
    """Run `blocks` in order, keeping only the final output for backward. During backward each block's input is
    recomputed from its output with `inverse`, so activation memory does not grow with the number of blocks.
    x must require grad (the blocks' own parameters are reached through the blocks, not as inputs)."""
    return _RevFunction.apply(x, *blocks)


class _RevFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, *blocks):
        with torch.no_grad():
            y = x
            for b in blocks:
                y = b(y)
        ctx.blocks = blocks
        ctx.save_for_backward(y)                     # the only tensor kept: the last output
        return y

    @staticmethod
    def backward(ctx, dy):
        (y,) = ctx.saved_tensors
        y = y.detach()
        for block in reversed(ctx.blocks):
            y1, y2 = y.chunk(2, dim=1)
            dy1, dy2 = dy.chunk(2, dim=1)
            with torch.enable_grad():
                y1 = y1.clone().requires_grad_(True)
                g = block.G(y1)
                g.backward(dy2)                      # accumulates into G's parameters, fills y1.grad
                dy1_total = dy1 + y1.grad
                x2 = (y2 - g).detach().requires_grad_(True)     # the input, recomputed from the output
                f = block.F(x2)
                f.backward(dy1_total)                # accumulates into F's parameters, fills x2.grad
            x1 = (y1.detach() - f.detach())
            y = torch.cat([x1, x2.detach()], dim=1)  # this block's input is the previous block's output
            dy = torch.cat([dy1_total, dy2 + x2.grad], dim=1)
        return (dy,) + (None,) * len(ctx.blocks)
