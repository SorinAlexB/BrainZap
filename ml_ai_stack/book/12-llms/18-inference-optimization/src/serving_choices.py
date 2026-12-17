"""Choices you make when you run an open model yourself.

Three small tools for chapter 12.18:

- `quant_drift` measures how far a quantized model has moved from the original,
  token by token (KL divergence and top-1 agreement), which a loss average hides.
- `acceptance_profile` measures how often a draft would be accepted, position by
  position, and how that depends on the draft and on the sampling temperature.
- `memory_plan` and `pick_format` check whether weights plus KV cache fit a device,
  and choose the highest-precision weight format that does.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

GIB = 1024**3


@dataclass
class Drift:
    kl: float               # mean KL(p_ref || p_q) in nats per token
    kl_p99: float           # 99th percentile of the per-token KL
    top1_agree: float       # share of positions where both models pick the same argmax
    loss_ref: float         # mean cross-entropy of the reference model
    loss_q: float           # mean cross-entropy of the quantized model


@torch.no_grad()
def quant_drift(ref_model, q_model, data: torch.Tensor, n_windows: int = 128, seed: int = 7) -> Drift:
    """Compare two models on the same random windows of `data`, position by position."""
    ctx = ref_model.cfg.context_length
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(data) - ctx - 1, (n_windows,), generator=g)
    x = torch.stack([data[s:s + ctx] for s in starts])
    y = torch.stack([data[s + 1:s + ctx + 1] for s in starts])
    lr = F.log_softmax(ref_model(x)[0], dim=-1)
    lq = F.log_softmax(q_model(x)[0], dim=-1)
    kl = (lr.exp() * (lr - lq)).sum(-1).flatten()
    agree = (lr.argmax(-1) == lq.argmax(-1)).float().mean()
    loss_r = F.nll_loss(lr.flatten(0, 1), y.flatten())
    loss_q = F.nll_loss(lq.flatten(0, 1), y.flatten())
    return Drift(kl.mean().item(), torch.quantile(kl, 0.99).item(), agree.item(), loss_r.item(), loss_q.item())


@torch.no_grad()
def acceptance_profile(target, draft, data: torch.Tensor, temperature: float = 1.0, n_windows: int = 32,
                       seed: int = 11) -> torch.Tensor:
    """Per-position acceptance rate alpha = sum_x min(p(x), q(x)) of a draft against a target.

    `target` is a CachedGPT. `draft` is either a CachedGPT or a (V, V) bigram table of
    next-token probabilities. Both are sampled at the same temperature (a bigram table is
    tempered as p ** (1 / T), renormalised). Temperature 0 means greedy decoding, where a
    draft token is accepted exactly when both argmaxes agree. Returns one alpha per position.
    """
    if temperature < 0:
        raise ValueError("temperature must be >= 0")
    ctx = target.cfg.context_length
    g = torch.Generator().manual_seed(seed)
    starts = torch.randint(0, len(data) - ctx, (n_windows,), generator=g)
    x = torch.stack([data[s:s + ctx] for s in starts])
    logits = target(x)[0]
    if temperature == 0:
        dq = draft[x] if isinstance(draft, torch.Tensor) else draft(x)[0]
        return (logits.argmax(-1) == dq.argmax(-1)).float().flatten()
    p = F.softmax(logits / temperature, dim=-1)
    if isinstance(draft, torch.Tensor):
        q = draft[x] ** (1 / temperature)
        q = q / q.sum(-1, keepdim=True)
    else:
        q = F.softmax(draft(x)[0] / temperature, dim=-1)
    return torch.minimum(p, q).sum(-1).flatten()


# Bits per weight, scales included. GGUF files (llama.cpp, Ollama, LM Studio) follow gguf_sizes.py.
GGUF_FORMATS = {
    "F16": 16.0,
    "Q8_0": 8.5,
    "Q6_K": 6.5625,
    "Q5_K": 5.5,
    "Q4_K": 4.5,
    "Q3_K": 3.4375,
    "Q2_K": 2.625,
}
# Checkpoint formats a GPU server such as vLLM loads. FP8 with per-channel scales costs a
# negligible fraction of a bit; int4 AWQ/GPTQ stores an fp16 scale and a 4-bit zero point
# per group of 128 weights: 4 + (16 + 4) / 128 = 4.16 bits.
GPU_FORMATS = {
    "bf16": 16.0,
    "fp8": 8.0,
    "int4-awq": 4 + 20 / 128,
}
FORMATS = {**GGUF_FORMATS, **GPU_FORMATS}


@dataclass
class Plan:
    fmt: str
    weights_gib: float
    kv_gib: float
    overhead_gib: float
    total_gib: float
    fits: bool


def memory_plan(params_billion: float, fmt: str, n_layers: int, n_kv_heads: int, d_head: int,
                context: int, batch: int, memory_gib: float, kv_bytes: float = 2.0,
                overhead_gib: float = 1.0) -> Plan:
    """Weights + KV cache + a fixed allowance for activations and the runtime."""
    weights = params_billion * 1e9 * FORMATS[fmt] / 8 / GIB
    kv = 2 * n_layers * n_kv_heads * d_head * context * batch * kv_bytes / GIB
    total = weights + kv + overhead_gib
    return Plan(fmt, weights, kv, overhead_gib, total, total <= memory_gib)


def pick_format(params_billion: float, memory_gib: float, formats: dict[str, float] = GGUF_FORMATS,
                **arch) -> Plan | None:
    """The highest-precision format in `formats` whose plan fits, or None if none does."""
    for fmt in sorted(formats, key=formats.get, reverse=True):
        plan = memory_plan(params_billion, fmt, memory_gib=memory_gib, **arch)
        if plan.fits:
            return plan
    return None
