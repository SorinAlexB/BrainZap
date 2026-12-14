"""Move weights between our GPT (gpt_scratch.py) and the GPT-2 checkpoint layout (chapter 12.7, Step 7).

GPT-2's published tensors use Conv1D layers that store weights as (in, out), fuse the query, key and
value maps into one `c_attn`, and name things `wte`, `wpe`, `h.0.ln_1`, ... The functions here convert
in both directions, so a round trip can be tested offline without downloading anything.
"""
from __future__ import annotations

import torch

from gpt_scratch import GPT, GPTConfig

# (d_model, n_layers, n_heads) of the four published GPT-2 sizes
GPT2_SIZES = {"small": (768, 12, 12), "medium": (1024, 24, 16), "large": (1280, 36, 20), "xl": (1600, 48, 25)}


def gpt2_config(size: str = "small", vocab_size: int = 50257, context_length: int = 1024) -> GPTConfig:
    """The configuration of a published GPT-2 size (qkv biases on, tied head, layer-norm eps 1e-5)."""
    d, layers, heads = GPT2_SIZES[size]
    return GPTConfig(vocab_size=vocab_size, context_length=context_length, d_model=d, n_heads=heads,
                     n_layers=layers, dropout=0.0, tie_weights=True, qkv_bias=True)


def gpt2_param_count(cfg: GPTConfig) -> int:
    """Parameter count with tied head: 12 d^2 + 10 d per block, plus 3 d per block if q, k, v have biases."""
    d = cfg.d_model
    per_block = 12 * d * d + 10 * d + (3 * d if cfg.qkv_bias else 0)
    return cfg.n_layers * per_block + cfg.vocab_size * d + cfg.context_length * d + 2 * d


def assign(param: torch.nn.Parameter, value: torch.Tensor, name: str = "") -> None:
    """Copy `value` into `param`, raising if the shapes differ (no silent broadcasting)."""
    if tuple(param.shape) != tuple(value.shape):
        raise ValueError(f"shape mismatch for {name or 'parameter'}: model {tuple(param.shape)} vs checkpoint {tuple(value.shape)}")
    with torch.no_grad():
        param.copy_(value)


def split_fused_qkv(weight: torch.Tensor, bias: torch.Tensor | None = None):
    """Split GPT-2's fused c_attn, weight (d, 3d) and bias (3d,), into (q, k, v) pieces along the output axis."""
    d = weight.shape[0]
    if weight.shape[1] != 3 * d:
        raise ValueError(f"c_attn weight should be (d, 3d), got {tuple(weight.shape)}")
    ws = weight.split(d, dim=1)
    bs = bias.split(d) if bias is not None else (None, None, None)
    return list(zip(ws, bs))


def export_gpt2_state_dict(model: GPT, prefix: str = "transformer.") -> dict[str, torch.Tensor]:
    """Write our model's weights under GPT-2 (Hugging Face) names and layouts."""
    if not (model.cfg.qkv_bias and model.cfg.tie_weights):
        raise ValueError("GPT-2 layout needs qkv_bias=True and tie_weights=True")
    sd: dict[str, torch.Tensor] = {}
    def put(name, t):
        sd[prefix + name] = t.detach().clone().contiguous()
    put("wte.weight", model.tok_emb.weight)
    put("wpe.weight", model.pos_emb.weight)
    for i, blk in enumerate(model.blocks):
        a, h = blk.attn, f"h.{i}."
        put(h + "ln_1.weight", blk.ln1.scale); put(h + "ln_1.bias", blk.ln1.shift)
        put(h + "attn.c_attn.weight", torch.cat([a.W_q.weight.T, a.W_k.weight.T, a.W_v.weight.T], dim=1))
        put(h + "attn.c_attn.bias", torch.cat([a.W_q.bias, a.W_k.bias, a.W_v.bias]))
        put(h + "attn.c_proj.weight", a.out_proj.weight.T); put(h + "attn.c_proj.bias", a.out_proj.bias)
        put(h + "ln_2.weight", blk.ln2.scale); put(h + "ln_2.bias", blk.ln2.shift)
        put(h + "mlp.c_fc.weight", blk.ff.fc1.weight.T); put(h + "mlp.c_fc.bias", blk.ff.fc1.bias)
        put(h + "mlp.c_proj.weight", blk.ff.fc2.weight.T); put(h + "mlp.c_proj.bias", blk.ff.fc2.bias)
    put("ln_f.weight", model.ln_f.scale); put("ln_f.bias", model.ln_f.shift)
    sd["lm_head.weight"] = sd[prefix + "wte.weight"]
    return sd


def load_gpt2_state_dict(model: GPT, sd: dict[str, torch.Tensor], prefix: str = "transformer.") -> None:
    """Load GPT-2 named tensors into our model (the inverse of `export_gpt2_state_dict`)."""
    if not (model.cfg.qkv_bias and model.cfg.tie_weights):
        raise ValueError("GPT-2 layout needs qkv_bias=True and tie_weights=True")
    g = lambda name: sd[prefix + name]                       # noqa: E731
    assign(model.tok_emb.weight, g("wte.weight"), "wte")     # the head is tied to this matrix
    assign(model.pos_emb.weight, g("wpe.weight"), "wpe")
    for i, blk in enumerate(model.blocks):
        a, h = blk.attn, f"h.{i}."
        assign(blk.ln1.scale, g(h + "ln_1.weight"), h + "ln_1.weight"); assign(blk.ln1.shift, g(h + "ln_1.bias"), h + "ln_1.bias")
        parts = split_fused_qkv(g(h + "attn.c_attn.weight"), g(h + "attn.c_attn.bias"))
        for lin, (w, b), nm in zip((a.W_q, a.W_k, a.W_v), parts, "qkv"):
            assign(lin.weight, w.T, h + f"attn.c_attn.{nm}.weight")        # Conv1D (in, out) -> Linear (out, in)
            assign(lin.bias, b, h + f"attn.c_attn.{nm}.bias")
        assign(a.out_proj.weight, g(h + "attn.c_proj.weight").T, h + "attn.c_proj.weight")
        assign(a.out_proj.bias, g(h + "attn.c_proj.bias"), h + "attn.c_proj.bias")
        assign(blk.ln2.scale, g(h + "ln_2.weight"), h + "ln_2.weight"); assign(blk.ln2.shift, g(h + "ln_2.bias"), h + "ln_2.bias")
        assign(blk.ff.fc1.weight, g(h + "mlp.c_fc.weight").T, h + "mlp.c_fc.weight")
        assign(blk.ff.fc1.bias, g(h + "mlp.c_fc.bias"), h + "mlp.c_fc.bias")
        assign(blk.ff.fc2.weight, g(h + "mlp.c_proj.weight").T, h + "mlp.c_proj.weight")
        assign(blk.ff.fc2.bias, g(h + "mlp.c_proj.bias"), h + "mlp.c_proj.bias")
    assign(model.ln_f.scale, g("ln_f.weight"), "ln_f.weight"); assign(model.ln_f.shift, g("ln_f.bias"), "ln_f.bias")
