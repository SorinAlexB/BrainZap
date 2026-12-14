"""A Transformer encoder-decoder from scratch in PyTorch (Vaswani et al., 2017).

Only nn.Linear, nn.Embedding and nn.Parameter are used as building blocks; attention,
layer norm, positional encodings and the layers themselves are written out here.
Parameter names follow torch.nn.TransformerEncoderLayer / DecoderLayer so that weights
can be copied across and the outputs compared.
"""
from __future__ import annotations

import math
import warnings

import torch
from torch import nn


class LayerNorm(nn.Module):
    """y = gamma * (x - mean) / sqrt(var + eps) + beta, over the last dimension (biased variance)."""

    def __init__(self, d: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.bias = nn.Parameter(torch.zeros(d))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = x.mean(-1, keepdim=True)
        var = x.var(-1, keepdim=True, unbiased=False)
        return self.weight * (x - mean) / torch.sqrt(var + self.eps) + self.bias


def sinusoidal_positions(length: int, d: int) -> torch.Tensor:
    """PE[pos, 2i] = sin(pos / 10000^(2i/d)), PE[pos, 2i+1] = cos(pos / 10000^(2i/d)). Shape (length, d)."""
    pos = torch.arange(length, dtype=torch.float32)[:, None]
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2, dtype=torch.float32) / d)
    pe = torch.zeros(length, d)
    pe[:, 0::2] = torch.sin(pos * freq)
    pe[:, 1::2] = torch.cos(pos * freq)
    return pe


class MultiHeadAttention(nn.Module):
    """Multi-head attention with nn.MultiheadAttention's parameter layout (in_proj_weight, out_proj)."""

    def __init__(self, d_model: int, n_heads: int) -> None:
        super().__init__()
        assert d_model % n_heads == 0
        self.h, self.d = n_heads, d_model // n_heads
        self.in_proj_weight = nn.Parameter(torch.empty(3 * d_model, d_model))
        self.in_proj_bias = nn.Parameter(torch.zeros(3 * d_model))
        self.out_proj = nn.Linear(d_model, d_model)
        nn.init.xavier_uniform_(self.in_proj_weight)

    def forward(self, q_in, kv_in, causal: bool = False, key_padding_mask=None) -> torch.Tensor:
        """q_in (B, Tq, E), kv_in (B, Tk, E). key_padding_mask (B, Tk) bool, True = padding."""
        W_q, W_k, W_v = self.in_proj_weight.chunk(3)
        b_q, b_k, b_v = self.in_proj_bias.chunk(3)
        B, Tq, E = q_in.shape
        Tk = kv_in.shape[1]
        split = lambda x, t: x.view(B, t, self.h, self.d).transpose(1, 2)  # noqa: E731  (B, h, t, d)
        q = split(q_in @ W_q.T + b_q, Tq)
        k = split(kv_in @ W_k.T + b_k, Tk)
        v = split(kv_in @ W_v.T + b_v, Tk)
        scores = q @ k.transpose(-1, -2) / math.sqrt(self.d)              # (B, h, Tq, Tk)
        if causal:
            blocked = torch.ones(Tq, Tk, dtype=torch.bool, device=q.device).triu(1)
            scores = scores.masked_fill(blocked, float("-inf"))
        if key_padding_mask is not None:
            scores = scores.masked_fill(key_padding_mask[:, None, None, :], float("-inf"))
        weights = torch.softmax(scores, dim=-1)
        self.last_weights = weights.detach()                                 # kept for inspection
        out = weights @ v                                                    # (B, h, Tq, d)
        return self.out_proj(out.transpose(1, 2).reshape(B, Tq, E))


class EncoderLayer(nn.Module):
    """Self-attention and a feed-forward network, each wrapped in a residual connection and layer norm.

    norm_first=False is the original post-LN layout: x = LN(x + sublayer(x)).
    norm_first=True is pre-LN: x = x + sublayer(LN(x)), which trains more stably when deep.
    """

    def __init__(self, d_model: int, n_heads: int, d_ff: int, norm_first: bool = False) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm1 = LayerNorm(d_model)
        self.norm2 = LayerNorm(d_model)
        self.norm_first = norm_first

    def _ff(self, x):
        return self.linear2(torch.relu(self.linear1(x)))

    def forward(self, x, key_padding_mask=None):
        if self.norm_first:
            h = self.norm1(x)
            x = x + self.self_attn(h, h, key_padding_mask=key_padding_mask)
            return x + self._ff(self.norm2(x))
        x = self.norm1(x + self.self_attn(x, x, key_padding_mask=key_padding_mask))
        return self.norm2(x + self._ff(x))


class DecoderLayer(nn.Module):
    """Causal self-attention, cross-attention to the encoder output, feed-forward; each residual + LN."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, norm_first: bool = False) -> None:
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, n_heads)
        self.multihead_attn = MultiHeadAttention(d_model, n_heads)
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.norm1, self.norm2, self.norm3 = LayerNorm(d_model), LayerNorm(d_model), LayerNorm(d_model)
        self.norm_first = norm_first

    def _ff(self, x):
        return self.linear2(torch.relu(self.linear1(x)))

    def forward(self, y, memory, memory_padding_mask=None):
        if self.norm_first:
            h = self.norm1(y)
            y = y + self.self_attn(h, h, causal=True)
            y = y + self.multihead_attn(self.norm2(y), memory, key_padding_mask=memory_padding_mask)
            return y + self._ff(self.norm3(y))
        y = self.norm1(y + self.self_attn(y, y, causal=True))
        y = self.norm2(y + self.multihead_attn(y, memory, key_padding_mask=memory_padding_mask))
        return self.norm3(y + self._ff(y))


class Seq2SeqTransformer(nn.Module):
    """Token embeddings + sinusoidal positions -> N encoder layers; N decoder layers -> vocabulary logits."""

    def __init__(self, vocab: int, d_model: int = 64, n_heads: int = 4, d_ff: int = 128, n_layers: int = 2,
                 max_len: int = 64, norm_first: bool = True, use_positions: bool = True) -> None:
        super().__init__()
        self.d_model = d_model
        self.src_embed = nn.Embedding(vocab, d_model)
        self.tgt_embed = nn.Embedding(vocab, d_model)
        self.register_buffer("pe", sinusoidal_positions(max_len, d_model) * float(use_positions))
        self.encoder = nn.ModuleList([EncoderLayer(d_model, n_heads, d_ff, norm_first) for _ in range(n_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(d_model, n_heads, d_ff, norm_first) for _ in range(n_layers)])
        self.enc_norm = LayerNorm(d_model) if norm_first else nn.Identity()  # pre-LN needs a final norm
        self.dec_norm = LayerNorm(d_model) if norm_first else nn.Identity()
        self.out = nn.Linear(d_model, vocab)

    def _embed(self, table: nn.Embedding, tokens: torch.Tensor) -> torch.Tensor:
        return table(tokens) * math.sqrt(self.d_model) + self.pe[: tokens.shape[1]]

    def encode(self, src: torch.Tensor) -> torch.Tensor:
        x = self._embed(self.src_embed, src)
        for layer in self.encoder:
            x = layer(x)
        return self.enc_norm(x)

    def decode(self, tgt_in: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        y = self._embed(self.tgt_embed, tgt_in)
        for layer in self.decoder:
            y = layer(y, memory)
        return self.out(self.dec_norm(y))

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        return self.decode(tgt_in, self.encode(src))

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, bos: int, steps: int) -> torch.Tensor:
        """Generate `steps` tokens one at a time, always taking the most likely next token."""
        self.eval()
        memory = self.encode(src)
        out = torch.full((src.shape[0], 1), bos, dtype=torch.long, device=src.device)
        for _ in range(steps):
            next_tok = self.decode(out, memory)[:, -1].argmax(-1, keepdim=True)
            out = torch.cat([out, next_tok], dim=1)
        return out[:, 1:]


# ---- the toy task: reverse a sequence of digits ------------------------------------------------

BOS = 10          # start-of-sequence token for the decoder; digits are 0..9
VOCAB = 11


def reversal_batch(batch: int, length: int, generator: torch.Generator):
    """src: random digits; tgt: src reversed; tgt_in: BOS followed by tgt without its last token."""
    src = torch.randint(0, 10, (batch, length), generator=generator)
    tgt = src.flip(1)
    tgt_in = torch.cat([torch.full((batch, 1), BOS), tgt[:, :-1]], dim=1)
    return src, tgt_in, tgt


def train_reversal(steps: int = 1000, length: int = 8, batch: int = 64, lr: float = 2e-3, seed: int = 0,
                   **model_kwargs) -> tuple[Seq2SeqTransformer, list[float]]:
    """Train with teacher forcing and cross-entropy on fresh random batches. Returns (model, losses)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Seq2SeqTransformer(VOCAB, **model_kwargs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        model.train()
        src, tgt_in, tgt = reversal_batch(batch, length, gen)
        logits = model(src, tgt_in)
        loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


def reversal_accuracy(model: Seq2SeqTransformer, n: int = 1000, length: int = 8, seed: int = 123):
    """(token accuracy, whole-sequence accuracy) of greedy decoding on fresh sequences."""
    src, _, tgt = reversal_batch(n, length, torch.Generator().manual_seed(seed))
    pred = model.greedy_decode(src, BOS, length)
    return (pred == tgt).float().mean().item(), (pred == tgt).all(1).float().mean().item()


def count_parameters(model: nn.Module) -> int:
    """Trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def to_torch_transformer(model: Seq2SeqTransformer) -> nn.Transformer:
    """An nn.Transformer (pre-LN, no dropout) holding exactly the weights of our encoder and decoder stacks.

    nn.Transformer always applies a final LayerNorm after each stack, so only norm_first=True models map.
    """
    if not isinstance(model.enc_norm, LayerNorm):
        raise ValueError("only pre-LN (norm_first=True) models have the final norms nn.Transformer uses")
    first = model.encoder[0]
    with warnings.catch_warnings():   # nn.Transformer warns that its nested-tensor fast path is off for pre-LN
        warnings.simplefilter("ignore")
        ref = nn.Transformer(d_model=model.d_model, nhead=first.self_attn.h,
                             num_encoder_layers=len(model.encoder), num_decoder_layers=len(model.decoder),
                             dim_feedforward=first.linear1.out_features, dropout=0.0,
                             batch_first=True, norm_first=True)
    state = {}
    for name, value in model.state_dict().items():
        for ours, theirs in (("encoder.", "encoder.layers."), ("decoder.", "decoder.layers."),
                             ("enc_norm.", "encoder.norm."), ("dec_norm.", "decoder.norm.")):
            if name.startswith(ours):
                state[theirs + name[len(ours):]] = value
    ref.load_state_dict(state)
    return ref.to(next(model.parameters()).dtype)
