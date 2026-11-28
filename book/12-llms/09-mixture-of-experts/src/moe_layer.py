"""Sparse mixture-of-experts layer and a tiny MoE language model, chapter 12.9.

Top-k routing with capacity, the load-balancing loss of Fedus et al. (2022), the importance loss of
Shazeer et al. (2017) and the router z-loss of Zoph et al. (2022). Reuses the attention and
tokenizer of chapter 12.7.
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path

_GPT_SRC = Path(__file__).resolve().parents[2] / "07-gpt-from-scratch" / "src"
if str(_GPT_SRC) not in sys.path:
    sys.path.append(str(_GPT_SRC))

import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from gpt_scratch import (CausalSelfAttention, CharTokenizer, GPTConfig, LayerNorm,  # noqa: E402,F401
                         FeedForward, get_batch)


class Expert(nn.Module):
    """One feed-forward expert: d -> d_ff -> GELU -> d."""

    def __init__(self, d_model: int, d_ff: int):
        super().__init__()
        self.fc1, self.fc2 = nn.Linear(d_model, d_ff), nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(F.gelu(self.fc1(x), approximate="tanh"))


def top_k_gates(logits: torch.Tensor, k: int, renormalize: bool = True) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Choose the k largest router logits per token.

    Returns (gates, indices, probs):
      probs   (N, E): softmax over all experts.
      indices (N, k): the chosen experts, best first.
      gates   (N, k): the weights applied to the chosen experts' outputs.
    renormalize=True : softmax over the k chosen logits only, so the gates sum to 1 (Shazeer et al. 2017, Mixtral).
    renormalize=False: the full-softmax probabilities of the chosen experts (Fedus et al. 2022, k = 1).
    """
    probs = logits.softmax(-1)
    top_logits, idx = logits.topk(k, dim=-1)
    gates = top_logits.softmax(-1) if renormalize else probs.gather(1, idx)
    return gates, idx, probs


def load_balancing_loss(probs: torch.Tensor, idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Auxiliary load-balancing loss of Fedus et al. (2022), generalised to top-k:

        L = E * sum_i f_i * P_i

    f_i = share of the N*k routing assignments that go to expert i (so sum_i f_i = 1, not differentiable),
    P_i = mean over tokens of the router probability of expert i (differentiable).
    L = 1 when the load and the probabilities are both uniform; L = E when everything goes to one expert.
    """
    N, k = idx.shape
    f = torch.bincount(idx.flatten(), minlength=n_experts).float() / (N * k)
    P = probs.mean(0)
    return n_experts * (f * P).sum()


def importance_loss(gates: torch.Tensor, idx: torch.Tensor, n_experts: int) -> torch.Tensor:
    """Importance loss of Shazeer et al. (2017): the squared coefficient of variation of the total gate
    weight each expert receives over the batch, CV(Importance)^2 = var / mean^2. Zero when balanced."""
    imp = torch.zeros(n_experts).index_add(0, idx.flatten(), gates.flatten())
    return imp.var(unbiased=False) / (imp.mean() ** 2 + 1e-10)


def router_z_loss(logits: torch.Tensor) -> torch.Tensor:
    """Router z-loss of Zoph et al. (2022): mean over tokens of (logsumexp of the router logits)^2.
    Keeps the logits small, which keeps the softmax numerically stable."""
    return torch.logsumexp(logits, dim=-1).pow(2).mean()


def expert_capacity(n_tokens: int, n_experts: int, k: int, capacity_factor: float) -> int:
    """Buffer size per expert: ceil(capacity_factor * k * n_tokens / n_experts)."""
    return math.ceil(capacity_factor * k * n_tokens / n_experts)


def assign_with_capacity(idx: torch.Tensor, n_experts: int, capacity: int) -> torch.Tensor:
    """Which of the N*k routing assignments fit. Within each expert, assignments are served in order of
    (choice rank, token position): every token's first choice before any second choice, then by token index.
    Returns a bool tensor (N, k): True = kept, False = dropped (the token is not processed by that expert).
    """
    N, k = idx.shape
    keep = torch.zeros(N, k, dtype=torch.bool)
    used = torch.zeros(n_experts, dtype=torch.long)
    for r in range(k):
        for t in range(N):
            e = int(idx[t, r])
            if used[e] < capacity:
                keep[t, r] = True
                used[e] += 1
    return keep


class MoELayer(nn.Module):
    """Sparse feed-forward layer: a router picks k of E experts per token, the outputs are mixed by the gates.

    forward(x) with x of shape (N, d) returns (y, stats). stats holds the router probabilities, the chosen
    experts, the kept mask, the per-expert loads and the auxiliary losses (balancing, importance, z).
    """

    def __init__(self, d_model: int, d_ff: int, n_experts: int, k: int = 2, capacity_factor: float | None = None,
                 renormalize: bool = True, noise_std: float = 0.0):
        super().__init__()
        if not 1 <= k <= n_experts:
            raise ValueError("need 1 <= k <= n_experts")
        self.E, self.k, self.cf, self.renorm, self.noise_std = n_experts, k, capacity_factor, renormalize, noise_std
        self.router = nn.Linear(d_model, n_experts, bias=False)
        nn.init.normal_(self.router.weight, std=0.02)
        self.experts = nn.ModuleList(Expert(d_model, d_ff) for _ in range(n_experts))

    def forward(self, x: torch.Tensor):
        N = x.shape[0]
        logits = self.router(x)
        routed = logits
        if self.training and self.noise_std > 0:
            routed = logits + self.noise_std * torch.randn_like(logits)   # exploration noise on the selection only
        gates, idx, _ = top_k_gates(routed, self.k, self.renorm)
        probs = logits.softmax(-1)
        if not self.renorm:
            gates = probs.gather(1, idx)
        if self.cf is None:
            keep = torch.ones(N, self.k, dtype=torch.bool)
        else:
            keep = assign_with_capacity(idx, self.E, expert_capacity(N, self.E, self.k, self.cf))
        y = torch.zeros_like(x)
        for e, expert in enumerate(self.experts):
            tok, slot = ((idx == e) & keep).nonzero(as_tuple=True)
            if len(tok):
                y.index_add_(0, tok, gates[tok, slot].unsqueeze(1) * expert(x[tok]))
        stats = {"probs": probs, "idx": idx, "gates": gates, "keep": keep,
                 "load": torch.bincount(idx.flatten(), minlength=self.E).float() / (N * self.k),
                 "dropped": 1 - keep.float().mean(),
                 "balance_loss": load_balancing_loss(probs, idx, self.E),
                 "importance_loss": importance_loss(gates, idx, self.E),
                 "z_loss": router_z_loss(logits)}
        return y, stats


# ---------------------------------------------------------------- parameter counting

def expert_params(d_model: int, d_ff: int) -> int:
    """Weights and biases of one two-matrix expert."""
    return 2 * d_model * d_ff + d_ff + d_model


def moe_ffn_params(d_model: int, d_ff: int, n_experts: int, k: int) -> tuple[int, int]:
    """(total, active-per-token) parameters of an MoE layer: E experts + router, k experts + router."""
    router = d_model * n_experts
    e = expert_params(d_model, d_ff)
    return n_experts * e + router, k * e + router


# ---------------------------------------------------------------- a tiny MoE language model

@dataclass
class MoEConfig:
    vocab_size: int
    context_length: int = 32
    d_model: int = 48
    n_heads: int = 4
    n_layers: int = 2
    n_experts: int = 4
    k: int = 1
    d_ff: int = 192
    capacity_factor: float | None = None
    renormalize: bool = False
    noise_std: float = 0.0
    dense: bool = False                 # True: ordinary FeedForward of width d_ff instead of MoE


class MoEBlock(nn.Module):
    """Pre-norm block whose feed-forward part is an MoELayer (or a dense FFN for the baseline)."""

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        g = GPTConfig(cfg.vocab_size, cfg.context_length, cfg.d_model, cfg.n_heads, cfg.n_layers)
        self.ln1, self.ln2 = LayerNorm(cfg.d_model), LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(g)
        self.dense = cfg.dense
        if cfg.dense:
            self.ff = Expert(cfg.d_model, cfg.d_ff)
        else:
            self.ff = MoELayer(cfg.d_model, cfg.d_ff, cfg.n_experts, cfg.k, cfg.capacity_factor,
                               cfg.renormalize, cfg.noise_std)

    def forward(self, x: torch.Tensor):
        x = x + self.attn(self.ln1(x))
        h = self.ln2(x)
        if self.dense:
            return x + self.ff(h), None
        B, T, D = h.shape
        y, stats = self.ff(h.reshape(B * T, D))
        return x + y.reshape(B, T, D), stats


class MoEGPT(nn.Module):
    """GPT of chapter 12.7 with MoE feed-forward blocks. forward returns (logits, loss, aux), where aux is the
    mean load-balancing loss over layers (0 for the dense model) and the per-layer stats are in `last_stats`."""

    def __init__(self, cfg: MoEConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        self.blocks = nn.ModuleList(MoEBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear) and m.bias is not None:
                nn.init.zeros_(m.bias)
        self.head.weight = self.tok_emb.weight
        self.last_stats: list = []

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        B, T = idx.shape
        x = self.tok_emb(idx) + self.pos_emb(torch.arange(T))
        self.last_stats = []
        for blk in self.blocks:
            x, s = blk(x)
            self.last_stats.append(s)
        logits = self.head(self.ln_f(x))
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten()) if targets is not None else None
        aux = torch.stack([s["balance_loss"] for s in self.last_stats]).mean() if self.last_stats[0] is not None else torch.tensor(0.0)
        return logits, loss, aux


def train_moe(model: MoEGPT, data: torch.Tensor, steps: int, batch: int = 32, lr: float = 3e-3,
              aux_weight: float = 0.01, seed: int = 0) -> dict[str, list[float]]:
    """AdamW on cross-entropy + aux_weight * balancing loss. Returns the per-step losses."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.95))
    hist = {"ce": [], "aux": []}
    model.train()
    for _ in range(steps):
        x, y = get_batch(data, model.cfg.context_length, batch, g)
        _, ce, aux = model(x, y)
        loss = ce + aux_weight * aux
        opt.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        hist["ce"].append(ce.item())
        hist["aux"].append(float(aux))
    return hist


@torch.no_grad()
def eval_loss(model: MoEGPT, data: torch.Tensor, batches: int = 20, batch: int = 64, seed: int = 123) -> float:
    g = torch.Generator().manual_seed(seed)
    model.eval()
    out = [model(*get_batch(data, model.cfg.context_length, batch, g))[1].item() for _ in range(batches)]
    model.train()
    return sum(out) / len(out)
