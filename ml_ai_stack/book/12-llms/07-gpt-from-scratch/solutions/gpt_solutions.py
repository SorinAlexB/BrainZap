"""Reference solutions for the chapter 12.7 exercises.

Exercise 4 (remove the mask). Without the causal mask, position t can attend
to position t+1, which is exactly the token it must predict. The model learns
to copy it, the training loss falls toward 0, and generation is garbage,
because at generation time the future token does not exist yet.

Exercise 5 (positions). With one layer and no position embeddings, the output
at the last position is softmax-weighted sums over the multiset of earlier
token vectors, plus a function of the last token: shuffling earlier tokens
cannot change it. With two layers it does change: the layer-1 vector at
position i depends on the prefix x_1..x_i, so the causal mask itself leaks
order information. Causal models without position embeddings can learn some
positional information this way (Haviv et al. 2022), but explicit positions
are the reliable route.
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from gpt_scratch import GPT, CausalSelfAttention, GPTConfig


def gpt_param_formula(cfg: GPTConfig) -> int:
    """Exercise 1: parameters of gpt_scratch.GPT in closed form.

    Per block: W_q, W_k, W_v (3 d^2, no bias) + out_proj (d^2 + d)
    + two LayerNorms (4 d) + FF (d*4d + 4d + 4d*d + d) = 12 d^2 + 10 d.
    Embeddings V d + T d, final LayerNorm 2 d, head V d unless tied.
    """
    d, V, T, L = cfg.d_model, cfg.vocab_size, cfg.context_length, cfg.n_layers
    total = L * (12 * d * d + 10 * d) + V * d + T * d + 2 * d
    if not cfg.tie_weights:
        total += V * d
    return total


def perplexity_from_loss(loss_nats: float) -> float:
    """Exercise 2: perplexity is exp of the mean cross-entropy in nats."""
    return math.exp(loss_nats)


def _allowed(key_padding: torch.Tensor) -> torch.Tensor:
    """(B, 1, T, T) boolean: True where query i may attend to key j (causal, no padded keys, self always)."""
    B, T = key_padding.shape
    causal = torch.tril(torch.ones(T, T, dtype=torch.bool))
    eye = torch.eye(T, dtype=torch.bool)
    return (causal[None] & (~key_padding[:, None, :] | eye[None]))[:, None]


def _qkv(attn: CausalSelfAttention, x: torch.Tensor):
    B, T, D = x.shape
    h, dh = attn.n_heads, attn.d_head
    return tuple(W(x).view(B, T, h, dh).transpose(1, 2) for W in (attn.W_q, attn.W_k, attn.W_v))


def padded_attention(attn: CausalSelfAttention, x: torch.Tensor, key_padding: torch.Tensor) -> torch.Tensor:
    """Exercise 3: causal attention that also hides padded keys (left padding), written by hand.

    Each position may attend to itself, so no softmax row is empty; the outputs at padded positions
    are meaningless and should be ignored. Outputs at real positions depend only on real tokens.
    """
    B, T, D = x.shape
    q, k, v = _qkv(attn, x)
    scores = q @ k.transpose(-2, -1) / math.sqrt(attn.d_head)
    scores = scores.masked_fill(~_allowed(key_padding), float("-inf"))
    out = torch.softmax(scores, dim=-1) @ v
    return attn.out_proj(out.transpose(1, 2).reshape(B, T, D))


def sdpa_attention(attn: CausalSelfAttention, x: torch.Tensor, key_padding: torch.Tensor | None = None) -> torch.Tensor:
    """The same layer computed with PyTorch's fused attention kernel (optionally with a key-padding mask)."""
    B, T, D = x.shape
    q, k, v = _qkv(attn, x)
    if key_padding is None:
        out = F.scaled_dot_product_attention(q, k, v, is_causal=True)
    else:
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=_allowed(key_padding))
    return attn.out_proj(out.transpose(1, 2).reshape(B, T, D))


def zero_positions(model: GPT) -> GPT:
    """Exercise 5: remove position information by zeroing and freezing the position embeddings."""
    with torch.no_grad():
        model.pos_emb.weight.zero_()
    model.pos_emb.weight.requires_grad_(False)
    return model


def last_position_changes_when_prefix_shuffled(model: GPT, idx: torch.Tensor, seed: int = 0) -> float:
    """Max change in the last position's logits after shuffling all earlier tokens."""
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(idx.shape[1] - 1, generator=g)
    shuffled = torch.cat([idx[:, :-1][:, perm], idx[:, -1:]], dim=1)
    model.eval()
    with torch.no_grad():
        a = model(idx)[0][:, -1]
        b = model(shuffled)[0][:, -1]
    return (a - b).abs().max().item()

# Exercise 1 answer: GPT-2 medium by the formula has 354,749,440 parameters;
# q, k, v biases add 3 * 1024 * 24 = 73,728. Exercise 2: e^1.5 = 4.48 perplexity,
# 1.5 / ln 2 = 2.16 bits per character.
