"""Soft prompts, IA3, BitFit and per-matrix LoRA for the tiny GPT of chapter 12.13 (Step 7).

Every method freezes the pretrained weights and trains a small set of new or existing numbers.
"""
from __future__ import annotations

import math
from dataclasses import replace

import torch
import torch.nn as nn

from lora import LoRALinear
from lora_gpt import TinyGPT


def freeze(model: nn.Module) -> nn.Module:
    for p in model.parameters():
        p.requires_grad_(False)
    return model


# ---------- prompt tuning ----------

class SoftPromptGPT(nn.Module):
    """Prepend k trainable embedding vectors to the input; the whole GPT stays frozen.

    The prompt takes k of the model's block_size positions, so inputs are at most block_size - k tokens
    (the `cfg` attribute reports that shorter length). The logits of the k prompt positions are dropped.
    """

    def __init__(self, base: TinyGPT, k: int, seed: int = 0) -> None:
        super().__init__()
        self.base = freeze(base)
        self.k = k
        self.cfg = replace(base.cfg, block_size=base.cfg.block_size - k)
        g = torch.Generator().manual_seed(seed)
        # start from the embeddings of k random vocabulary items, as is usual for prompt tuning
        ids = torch.randint(0, base.cfg.vocab_size, (k,), generator=g)
        self.prompt = nn.Parameter(base.tok_emb.weight[ids].detach().clone())

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        b, t = idx.shape
        x = torch.cat([self.prompt.expand(b, -1, -1), self.base.tok_emb(idx)], dim=1)
        x = x + self.base.pos_emb(torch.arange(self.k + t, device=idx.device))
        for blk in self.base.blocks:
            x = blk(x)
        return self.base.head(self.base.ln_f(x))[:, self.k:]


# ---------- IA3 ----------

class IA3QKV(nn.Module):
    """The fused qkv layer with learned element-wise scales on the keys and values (initialised to 1)."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        d = base.out_features // 3
        self.l_k = nn.Parameter(torch.ones(d))
        self.l_v = nn.Parameter(torch.ones(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        q, k, v = self.base(x).chunk(3, dim=-1)
        return torch.cat([q, k * self.l_k, v * self.l_v], dim=-1)


class IA3Input(nn.Module):
    """A linear layer whose input is scaled element-wise by a learned vector (initialised to 1)."""

    def __init__(self, base: nn.Linear) -> None:
        super().__init__()
        self.base = base
        self.l = nn.Parameter(torch.ones(base.in_features))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x * self.l)


def add_ia3(model: TinyGPT) -> TinyGPT:
    """Freeze the model; scale K and V in every attention layer and the hidden activation of every MLP."""
    freeze(model)
    for blk in model.blocks:
        blk.attn.qkv = IA3QKV(blk.attn.qkv)
        blk.mlp.fc2 = IA3Input(blk.mlp.fc2)
    return model


def ia3_parameter_count(d_model: int, n_layers: int, d_ff: int | None = None) -> int:
    """Per layer: d for keys, d for values, d_ff for the MLP hidden activation (d_ff = 4 d by default)."""
    return n_layers * (2 * d_model + (d_ff or 4 * d_model))


# ---------- BitFit ----------

def apply_bitfit(model: nn.Module) -> nn.Module:
    """Train only the parameters named `bias` (linear layers and LayerNorm shifts); freeze everything else."""
    for name, p in model.named_parameters():
        p.requires_grad_(name.endswith("bias"))
    return model


# ---------- LoRA on chosen matrices ----------

class SliceLoRA(nn.Module):
    """LoRA on selected thirds (q, k, v) of a fused qkv layer; the other thirds stay exactly as they were."""

    def __init__(self, base: nn.Linear, r: int, alpha: float, which: tuple[str, ...]) -> None:
        super().__init__()
        self.base = base
        for p in base.parameters():
            p.requires_grad_(False)
        self.d = base.out_features // 3
        self.which = tuple("qkv".index(w) for w in which)
        self.scaling = alpha / r
        self.A = nn.ParameterList([nn.Parameter(torch.empty(r, base.in_features)) for _ in self.which])
        self.B = nn.ParameterList([nn.Parameter(torch.zeros(self.d, r)) for _ in self.which])
        for a in self.A:
            nn.init.kaiming_uniform_(a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        parts = list(self.base(x).chunk(3, dim=-1))
        for j, w in enumerate(self.which):
            parts[w] = parts[w] + (x @ self.A[j].T @ self.B[j].T) * self.scaling
        return torch.cat(parts, dim=-1)


def apply_matrix_lora(model: TinyGPT, r: int, alpha: float, matrices: str) -> TinyGPT:
    """LoRA on a named set of matrices. matrices is one of "qv", "attention" (qkv and proj), "ffn", "all"."""
    freeze(model)
    for blk in model.blocks:
        if matrices == "qv":
            blk.attn.qkv = SliceLoRA(blk.attn.qkv, r, alpha, ("q", "v"))
        if matrices in ("attention", "all"):
            blk.attn.qkv = LoRALinear(blk.attn.qkv, r, alpha)
            blk.attn.proj = LoRALinear(blk.attn.proj, r, alpha)
        if matrices in ("ffn", "all"):
            blk.mlp.fc1 = LoRALinear(blk.mlp.fc1, r, alpha)
            blk.mlp.fc2 = LoRALinear(blk.mlp.fc2, r, alpha)
        if matrices not in ("qv", "attention", "ffn", "all"):
            raise ValueError(matrices)
    return model


def matrix_lora_parameter_count(d_model: int, n_layers: int, r: int, matrices: str) -> int:
    """Trainable numbers: r * (in + out) for each adapted matrix (qv: two d x d slices of the fused layer)."""
    d, f = d_model, 4 * d_model
    per = {"qv": 2 * r * (d + d), "attention": r * (d + 3 * d) + r * (d + d), "ffn": 2 * r * (d + f),
           "all": r * (d + 3 * d) + r * (d + d) + 2 * r * (d + f)}[matrices]
    return n_layers * per
