"""Bottleneck adapters (Houlsby et al. 2019) for the tiny GPT of chapter 12.13, Step 6.

An adapter is a small bottleneck network added to the output of a sublayer: down-project to r dimensions, apply a
nonlinearity, project back up, and add the result to the input of the adapter (a residual). The up-projection starts at
zero, so a fresh adapter is the identity and the model starts out unchanged, as LoRA's B matrix does.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from lora_gpt import Block, TinyGPT


class Adapter(nn.Module):
    """h -> h + up(gelu(down(h))), with `up` initialised to zero."""

    def __init__(self, d_model: int, r: int):
        super().__init__()
        self.down = nn.Linear(d_model, r)
        self.up = nn.Linear(r, d_model)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return h + self.up(F.gelu(self.down(h)))


def adapter_parameter_count(d_model: int, r: int) -> int:
    """down: d r weights + r biases; up: r d weights + d biases, i.e. 2 d r + d + r."""
    return 2 * d_model * r + d_model + r


class AdaptedBlock(nn.Module):
    """A frozen transformer block with named adapters after the attention and after the MLP sublayer.

    forward:  x = x + adapter_attn(attn(ln1(x)));  x = x + adapter_mlp(mlp(ln2(x)))
    `active` selects which named adapter set is used; None bypasses all adapters (the original block).
    """

    def __init__(self, block: Block):
        super().__init__()
        self.block = block
        self.adapters = nn.ModuleDict()
        self.active: str | None = None

    def add(self, name: str, r: int) -> None:
        d = self.block.ln1.normalized_shape[0]
        self.adapters[name] = nn.ModuleDict({"attn": Adapter(d, r), "mlp": Adapter(d, r)})

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        a = self.adapters[self.active] if self.active is not None else None
        h = self.block.attn(self.block.ln1(x))
        x = x + (a["attn"](h) if a else h)
        h = self.block.mlp(self.block.ln2(x))
        return x + (a["mlp"](h) if a else h)


def add_adapters(model: TinyGPT, name: str, r: int) -> TinyGPT:
    """Freeze the model and wrap its blocks (on first use), then add a named adapter set of rank r to every block and
    make it active. Calling it again with another name adds a second set that can be swapped in."""
    for p in model.parameters():
        p.requires_grad_(False)
    for i, blk in enumerate(model.blocks):
        if not isinstance(blk, AdaptedBlock):
            model.blocks[i] = AdaptedBlock(blk)
        model.blocks[i].add(name, r)
    set_adapter(model, name)
    return model


def set_adapter(model: TinyGPT, name: str | None) -> None:
    """Choose the active adapter set for every block (None runs the original model) and make only it trainable."""
    for blk in model.blocks:
        blk.active = name
        for n, sets in blk.adapters.items():
            for p in sets.parameters():
                p.requires_grad_(n == name)


def adapter_state(model: TinyGPT, name: str) -> dict[str, torch.Tensor]:
    """The tensors of one adapter set only: what you would save and share, a tiny file next to the frozen base."""
    return {f"{i}.{k}": v.clone() for i, blk in enumerate(model.blocks) for k, v in blk.adapters[name].state_dict().items()}


def extra_multiply_adds_per_token(d_model: int, r: int, n_layers: int) -> int:
    """Multiply-adds an active adapter set adds per token: two adapters per layer, each a d x r and an r x d product."""
    return n_layers * 2 * (2 * d_model * r)
