"""A GPT (decoder-only Transformer) from scratch in PyTorch, chapter 12.7.

Every component is written out: layer norm, GELU, causal multi-head
self-attention, the feed-forward block, pre-norm residual blocks, learned
positional embeddings and the language-model head.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import nn


class CharTokenizer:
    """Maps each distinct character of a text to an id."""

    def __init__(self, text: str):
        self.chars = sorted(set(text))
        self.stoi = {c: i for i, c in enumerate(self.chars)}

    @property
    def vocab_size(self) -> int:
        return len(self.chars)

    def encode(self, s: str) -> list[int]:
        return [self.stoi[c] for c in s]

    def decode(self, ids) -> str:
        return "".join(self.chars[int(i)] for i in ids)


@dataclass
class GPTConfig:
    vocab_size: int
    context_length: int = 64
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    dropout: float = 0.0
    tie_weights: bool = True
    qkv_bias: bool = False        # GPT-2 has biases on the query, key and value maps


class LayerNorm(nn.Module):
    """y = scale * (x - mean) / sqrt(var + eps) + shift, over the last dimension."""

    def __init__(self, d: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.scale = nn.Parameter(torch.ones(d))
        self.shift = nn.Parameter(torch.zeros(d))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(dim=-1, keepdim=True)
        var = x.var(dim=-1, keepdim=True, unbiased=False)
        return self.scale * (x - mean) / torch.sqrt(var + self.eps) + self.shift


def gelu(x: torch.Tensor) -> torch.Tensor:
    """GELU, tanh approximation (as in GPT-2)."""
    return 0.5 * x * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (x + 0.044715 * x ** 3)))


class CausalSelfAttention(nn.Module):
    """Multi-head self-attention where position t only sees positions <= t."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        if cfg.d_model % cfg.n_heads:
            raise ValueError("d_model must be divisible by n_heads")
        self.n_heads, self.d_head = cfg.n_heads, cfg.d_model // cfg.n_heads
        self.W_q = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.qkv_bias)
        self.W_k = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.qkv_bias)
        self.W_v = nn.Linear(cfg.d_model, cfg.d_model, bias=cfg.qkv_bias)
        self.out_proj = nn.Linear(cfg.d_model, cfg.d_model)
        self.dropout = nn.Dropout(cfg.dropout)
        mask = torch.triu(torch.ones(cfg.context_length, cfg.context_length, dtype=torch.bool), diagonal=1)
        self.register_buffer("mask", mask, persistent=False)  # True above the diagonal = future
        self.last_weights: torch.Tensor | None = None         # softmax weights, before dropout
        self.last_dropped: torch.Tensor | None = None         # the weights actually used (after dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        # (B, T, D) -> (B, heads, T, d_head)
        q = self.W_q(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        k = self.W_k(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        v = self.W_v(x).view(B, T, self.n_heads, self.d_head).transpose(1, 2)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.d_head)        # (B, h, T, T)
        scores = scores.masked_fill(self.mask[:T, :T], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        self.last_weights = weights.detach()
        dropped = self.dropout(weights)
        self.last_dropped = dropped.detach()
        out = dropped @ v                                  # (B, h, T, d_head)
        out = out.transpose(1, 2).reshape(B, T, D)                       # concatenate heads
        return self.out_proj(out)


class FeedForward(nn.Module):
    """Position-wise MLP: d_model -> 4 d_model -> GELU -> d_model."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.d_model, 4 * cfg.d_model)
        self.fc2 = nn.Linear(4 * cfg.d_model, cfg.d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc2(gelu(self.fc1(x)))


class TransformerBlock(nn.Module):
    """Pre-norm block: x + Attn(LN(x)), then x + FF(LN(x))."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1, self.ln2 = LayerNorm(cfg.d_model), LayerNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg)
        self.ff = FeedForward(cfg)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop(self.attn(self.ln1(x)))
        x = x + self.drop(self.ff(self.ln2(x)))
        return x


class GPT(nn.Module):
    """Token + position embeddings, n_layers blocks, final norm, linear head to vocab logits."""

    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.pos_emb = nn.Embedding(cfg.context_length, cfg.d_model)
        self.drop = nn.Dropout(cfg.dropout)
        self.blocks = nn.ModuleList(TransformerBlock(cfg) for _ in range(cfg.n_layers))
        self.ln_f = LayerNorm(cfg.d_model)
        self.head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        self.apply(self._init)
        if cfg.tie_weights:
            self.head.weight = self.tok_emb.weight  # share the embedding matrix with the output layer

    @staticmethod
    def _init(m: nn.Module) -> None:
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        if isinstance(m, nn.Linear) and m.bias is not None:
            nn.init.zeros_(m.bias)

    def features(self, idx: torch.Tensor) -> torch.Tensor:
        """idx: (B, T) token ids. Returns the final-LayerNorm hidden states (B, T, d) that feed the head."""
        B, T = idx.shape
        if T > self.cfg.context_length:
            raise ValueError(f"sequence length {T} exceeds context_length {self.cfg.context_length}")
        pos = torch.arange(T, device=idx.device)
        x = self.drop(self.tok_emb(idx) + self.pos_emb(pos))
        for block in self.blocks:
            x = block(x)
        return self.ln_f(x)

    def forward(self, idx: torch.Tensor, targets: torch.Tensor | None = None):
        """idx: (B, T) token ids. Returns logits (B, T, V) and the mean cross-entropy if targets given."""
        logits = self.head(self.features(idx))
        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(logits.flatten(0, 1), targets.flatten())
        return logits, loss

    @torch.no_grad()
    def generate(self, idx: torch.Tensor, max_new_tokens: int, temperature: float = 1.0,
                 top_k: int | None = None, generator: torch.Generator | None = None) -> torch.Tensor:
        """Sample tokens one at a time, feeding each back in (temperature 0 means greedy)."""
        was_training = self.training
        self.eval()
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.context_length:])
            logits = logits[:, -1, :]
            if temperature == 0:
                nxt = logits.argmax(dim=-1, keepdim=True)
            else:
                logits = logits / temperature
                if top_k is not None:
                    kth = torch.topk(logits, top_k).values[:, -1, None]
                    logits = logits.masked_fill(logits < kth, float("-inf"))
                nxt = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=generator)
            idx = torch.cat([idx, nxt], dim=1)
        self.train(was_training)
        return idx


class TokenWindowDataset(torch.utils.data.Dataset):
    """Sliding windows over a token sequence: item i is (ids[i*stride : i*stride+L], the same shifted by one).

    stride=1 gives the most (heavily overlapping) windows; stride=L gives disjoint windows."""

    def __init__(self, ids, max_length: int, stride: int):
        if max_length < 1 or stride < 1:
            raise ValueError("max_length and stride must be positive")
        self.ids = torch.as_tensor(ids)
        self.max_length, self.stride = max_length, stride
        self.n = max(0, (len(self.ids) - max_length - 1) // stride + 1)

    def __len__(self) -> int:
        return self.n

    def __getitem__(self, i: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= i < self.n:
            raise IndexError(i)
        a = i * self.stride
        return self.ids[a:a + self.max_length], self.ids[a + 1:a + self.max_length + 1]


def count_parameters(model: nn.Module) -> int:
    """Number of distinct trainable parameters (tied weights counted once)."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def get_batch(data: torch.Tensor, context_length: int, batch_size: int,
              generator: torch.Generator) -> tuple[torch.Tensor, torch.Tensor]:
    """Random windows: x = data[i:i+T], y = data[i+1:i+T+1] (the next token at every position)."""
    ix = torch.randint(0, len(data) - context_length - 1, (batch_size,), generator=generator)
    x = torch.stack([data[i:i + context_length] for i in ix])
    y = torch.stack([data[i + 1:i + context_length + 1] for i in ix])
    return x, y


@torch.no_grad()
def estimate_loss(model: GPT, data: torch.Tensor, batches: int = 20, batch_size: int = 64,
                  seed: int = 123) -> float:
    """Mean loss over a fixed set of random windows (same windows every call)."""
    g = torch.Generator().manual_seed(seed)
    was_training = model.training
    model.eval()
    losses = [model(*get_batch(data, model.cfg.context_length, batch_size, g))[1].item() for _ in range(batches)]
    model.train(was_training)
    return sum(losses) / len(losses)


def train_gpt(model: GPT, train_data: torch.Tensor, steps: int, batch_size: int = 32, lr: float = 3e-3,
              weight_decay: float = 0.1, warmup: int = 50, seed: int = 0, grad_clip: float = 1.0,
              log_every: int = 0, val_data: torch.Tensor | None = None) -> list[float]:
    """AdamW with linear warmup then cosine decay to 10% of lr, and gradient clipping.

    Returns the training loss of every step. Prints train/val loss every log_every steps if > 0.
    """
    g = torch.Generator().manual_seed(seed)
    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": weight_decay},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.95))

    def lr_at(step: int) -> float:
        if step < warmup:
            return lr * (step + 1) / warmup
        progress = (step - warmup) / max(1, steps - warmup)
        return lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * progress)))

    losses = []
    model.train()
    for step in range(steps):
        for group in opt.param_groups:
            group["lr"] = lr_at(step)
        x, y = get_batch(train_data, model.cfg.context_length, batch_size, g)
        _, loss = model(x, y)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        opt.step()
        losses.append(loss.item())
        if log_every and (step % log_every == 0 or step == steps - 1):
            msg = f"step {step:5d}  train loss {sum(losses[-log_every:]) / len(losses[-log_every:]):.3f}"
            if val_data is not None:
                msg += f"  val loss {estimate_loss(model, val_data):.3f}"
            print(msg)
    return losses
