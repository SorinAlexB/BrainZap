"""A compact GPT and a pretraining loop for the scaling experiments of chapter 12.8.

The model is the one built in chapter 12.7 (pre-norm blocks, tied embeddings), written
compactly with PyTorch's fused attention so that many small runs fit in a minute.
The training loop shows the standard pretraining recipe: AdamW with decoupled weight decay on
matrices only, linear warmup then cosine decay, and gradient-norm clipping.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass

import torch
from torch import nn
from torch.nn import functional as F

from scaling_laws import warmup_cosine


@dataclass
class TinyConfig:
    vocab_size: int
    context: int = 64
    d_model: int = 32
    n_heads: int = 4
    n_layers: int = 2


class Block(nn.Module):
    """Pre-norm Transformer block: x + attn(LN(x)), then x + MLP(LN(x))."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        d = cfg.d_model
        self.h = cfg.n_heads
        self.ln1, self.ln2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, 4 * d), nn.GELU(), nn.Linear(4 * d, d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(self.ln1(x)).view(B, T, 3, self.h, D // self.h).permute(2, 0, 3, 1, 4)
        a = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.proj(a.transpose(1, 2).reshape(B, T, D))
        return x + self.mlp(self.ln2(x))


class TinyGPT(nn.Module):
    """Decoder-only Transformer with tied input/output embeddings."""

    def __init__(self, cfg: TinyConfig):
        super().__init__()
        self.cfg = cfg
        self.tok = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos = nn.Embedding(cfg.context, cfg.d_model)
        self.blocks = nn.ModuleList(Block(cfg) for _ in range(cfg.n_layers))
        self.ln = nn.LayerNorm(cfg.d_model)
        for m in self.modules():
            if isinstance(m, (nn.Linear, nn.Embedding)):
                nn.init.normal_(m.weight, std=0.02)
            if isinstance(m, nn.Linear):
                nn.init.zeros_(m.bias)

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.tok(idx) + self.pos(torch.arange(idx.shape[1]))
        for b in self.blocks:
            x = b(x)
        return self.ln(x) @ self.tok.weight.T


def non_embedding_params(model: TinyGPT) -> int:
    """Parameters outside the token and position embeddings: the N of Kaplan et al. (2020)."""
    emb = model.tok.weight.numel() + model.pos.weight.numel()
    return sum(p.numel() for p in model.parameters()) - emb


def param_groups(model: nn.Module, weight_decay: float) -> list[dict]:
    """Weight decay on matrices (dim >= 2) only; biases and LayerNorm gains are not decayed."""
    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    return [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}]


def batch_windows(data: torch.Tensor, context: int, batch: int, g: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows of `context` tokens and their one-step-shifted targets."""
    i = torch.randint(0, len(data) - context - 1, (batch,), generator=g)
    x = torch.stack([data[j:j + context] for j in i.tolist()])
    y = torch.stack([data[j + 1:j + context + 1] for j in i.tolist()])
    return x, y


@torch.no_grad()
def eval_loss(model: TinyGPT, data: torch.Tensor, n_windows: int = 256, seed: int = 123) -> float:
    """Mean next-token cross-entropy (nats) on fixed random windows of `data`."""
    model.eval()
    x, y = batch_windows(data, model.cfg.context, n_windows, torch.Generator().manual_seed(seed))
    loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten()).item()
    model.train()
    return loss


def pretrain(model: TinyGPT, data: torch.Tensor, steps: int, batch: int = 32, peak_lr: float = 3e-3,
             warmup: int = 30, weight_decay: float = 0.1, clip: float = 1.0, seed: int = 0) -> list[float]:
    """AdamW(0.9, 0.95) + warmup/cosine schedule + gradient clipping. Returns per-step training losses."""
    g = torch.Generator().manual_seed(seed)
    opt = torch.optim.AdamW(param_groups(model, weight_decay), lr=peak_lr, betas=(0.9, 0.95))
    losses = []
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = warmup_cosine(step, steps, peak_lr, warmup)
        x, y = batch_windows(data, model.cfg.context, batch, g)
        loss = F.cross_entropy(model(x).flatten(0, 1), y.flatten())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        opt.step()
        losses.append(loss.item())
    return losses


# --- data pipeline ---------------------------------------------------------------------------
def normalise(doc: str) -> str:
    """Lower-case and collapse whitespace: the key used for exact deduplication."""
    return " ".join(doc.lower().split())


def dedup_exact(docs: list[str]) -> list[str]:
    """Keep the first copy of each document, comparing SHA-256 hashes of the normalised text."""
    seen, out = set(), []
    for d in docs:
        h = hashlib.sha256(normalise(d).encode()).hexdigest()
        if h not in seen:
            seen.add(h)
            out.append(d)
    return out


def quality_ok(doc: str, min_words: int = 5, max_symbol_frac: float = 0.3) -> bool:
    """A toy heuristic filter: enough words, and not mostly digits or symbols."""
    if len(doc.split()) < min_words:
        return False
    symbols = sum(not (c.isalpha() or c.isspace()) for c in doc)
    return symbols / max(1, len(doc)) <= max_symbol_frac


def pack(token_docs: list[list[int]], block: int, eos: int) -> torch.Tensor:
    """Concatenate tokenised documents, each followed by `eos`, and cut into rows of `block` tokens.

    The leftover tail shorter than one block is dropped. No padding is ever needed.
    """
    stream = [t for doc in token_docs for t in doc + [eos]]
    n = len(stream) // block
    return torch.tensor(stream[:n * block]).view(n, block)


# --- experiments ---------------------------------------------------------------------------
def load_char_data(path: str, val_frac: float = 0.1) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Read a text file, map characters to ids, and split into (train, validation, vocabulary size)."""
    with open(path, encoding="utf-8") as f:
        text = f.read()
    chars = sorted(set(text))
    index = {c: i for i, c in enumerate(chars)}
    data = torch.tensor([index[c] for c in text])
    cut = int((1 - val_frac) * len(data))
    return data[:cut], data[cut:], len(chars)


def matmul_params(cfg: TinyConfig) -> int:
    """Weights that take part in a matrix multiplication for every token.

    Per block: W_qkv (3d^2), W_o (d^2), and the MLP (4d^2 + 4d^2) = 12 d^2. The tied output layer adds V d.
    Embedding lookups, biases and LayerNorm gains cost no matrix-multiply FLOPs.
    """
    return cfg.n_layers * 12 * cfg.d_model**2 + cfg.vocab_size * cfg.d_model


def count_step_flops(model: TinyGPT, batch: int, context: int, forward_only: bool = False) -> dict[str, int]:
    """FLOPs of one forward (+ backward) pass, counted by PyTorch, split into weight matmuls and attention.

    Counts a multiply-add as 2 FLOPs. 'weights' sums the linear layers (addmm/mm); 'attention' is the fused
    scaled-dot-product attention kernel (forward and, unless forward_only, backward).
    """
    from torch.utils.flop_counter import FlopCounterMode

    x = torch.randint(0, model.cfg.vocab_size, (batch, context))
    y = torch.randint(0, model.cfg.vocab_size, (batch, context))
    counter = FlopCounterMode(display=False)
    with counter:
        if forward_only:
            with torch.no_grad():
                model(x)
        else:
            F.cross_entropy(model(x).flatten(0, 1), y.flatten()).backward()
    per_op = {str(k): v for k, v in counter.get_flop_counts()["Global"].items()}
    attention = sum(v for k, v in per_op.items() if "scaled_dot_product" in k)
    weights = sum(v for k, v in per_op.items() if k in ("aten.addmm", "aten.mm", "aten.bmm"))
    return {"weights": weights, "attention": attention, "total": counter.get_total_flops()}


def train_and_eval(train: torch.Tensor, val: torch.Tensor, vocab_size: int, d_model: int, steps: int,
                   n_layers: int = 2, peak_lr: float = 1e-2, batch: int = 32, context: int = 64,
                   seed: int = 0) -> dict[str, float]:
    """Train one model from scratch with the full recipe and report its size, tokens seen and validation loss.

    The schedule is sized to `steps` (warmup, then cosine to 10% of peak), as a fair comparison between run
    lengths requires.
    """
    torch.manual_seed(seed)
    model = TinyGPT(TinyConfig(vocab_size, context=context, d_model=d_model, n_layers=n_layers))
    losses = pretrain(model, train, steps, batch=batch, peak_lr=peak_lr, warmup=min(30, steps // 5 + 1), seed=seed)
    return {"d_model": d_model, "N": non_embedding_params(model), "tokens": steps * batch * context,
            "train_loss": sum(losses[-20:]) / len(losses[-20:]), "val_loss": eval_loss(model, val)}
