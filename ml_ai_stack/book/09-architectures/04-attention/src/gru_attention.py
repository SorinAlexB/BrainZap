"""A GRU encoder-decoder with and without Bahdanau (additive) attention, on sequence reversal (chapter 9.4)."""
from __future__ import annotations

import torch
from torch import nn

PAD_BOS = 10          # start-of-sequence token for the decoder; digits are 0..9
VOCAB = 11


def reversal_data(batch: int, length: int, generator: torch.Generator):
    """src: random digits (B, T); tgt: src reversed; tgt_in: BOS followed by tgt without its last token."""
    src = torch.randint(0, 10, (batch, length), generator=generator)
    tgt = src.flip(1)
    tgt_in = torch.cat([torch.full((batch, 1), PAD_BOS), tgt[:, :-1]], dim=1)
    return src, tgt_in, tgt


class AdditiveAttention(nn.Module):
    """Bahdanau et al. (2015): score(s, h_j) = v . tanh(W_s s + W_h h_j), weights = softmax over the encoder positions,
    context = the weighted sum of the encoder states."""

    def __init__(self, dec_dim: int, enc_dim: int, att_dim: int = 32) -> None:
        super().__init__()
        self.W_s = nn.Linear(dec_dim, att_dim, bias=False)
        self.W_h = nn.Linear(enc_dim, att_dim)
        self.v = nn.Linear(att_dim, 1, bias=False)

    def scores(self, s: torch.Tensor, enc: torch.Tensor) -> torch.Tensor:
        """s: decoder states (B, T_dec, D_s); enc: encoder states (B, T_enc, D_h) -> scores (B, T_dec, T_enc)."""
        e = torch.tanh(self.W_s(s)[:, :, None, :] + self.W_h(enc)[:, None, :, :])    # (B, T_dec, T_enc, att)
        return self.v(e).squeeze(-1)

    def forward(self, s: torch.Tensor, enc: torch.Tensor):
        """Returns (context (B, T_dec, D_h), weights (B, T_dec, T_enc))."""
        w = torch.softmax(self.scores(s, enc), dim=-1)
        return w @ enc, w


class Seq2SeqGRU(nn.Module):
    """GRU encoder, GRU decoder run with teacher forcing.

    use_attention=False: the decoder starts from the encoder's final state and sees nothing else of the input.
    use_attention=True: at every decoder step the previous decoder state queries ALL encoder states and the context
    vector is fed to the decoder and to the output layer.
    """

    def __init__(self, use_attention: bool, hidden: int = 64, emb: int = 16, vocab: int = VOCAB) -> None:
        super().__init__()
        self.use_attention, self.hidden = use_attention, hidden
        self.src_emb, self.tgt_emb = nn.Embedding(vocab, emb), nn.Embedding(vocab, emb)
        self.encoder = nn.GRU(emb, hidden, batch_first=True)
        self.attn = AdditiveAttention(hidden, hidden) if use_attention else None
        self.cell = nn.GRUCell(emb + (hidden if use_attention else 0), hidden)
        self.out = nn.Linear(hidden * (2 if use_attention else 1), vocab)

    def encode(self, src: torch.Tensor):
        enc, h = self.encoder(self.src_emb(src))
        return enc, h[0]

    def step(self, y_prev: torch.Tensor, s: torch.Tensor, enc: torch.Tensor):
        """One decoder step: previous token (B,), previous state (B, H) -> logits (B, V), new state, weights or None."""
        x = self.tgt_emb(y_prev)
        w = None
        if self.use_attention:
            context, w = self.attn(s[:, None, :], enc)
            x = torch.cat([x, context[:, 0]], dim=-1)
        s = self.cell(x, s)
        feats = torch.cat([s, context[:, 0]], dim=-1) if self.use_attention else s
        return self.out(feats), s, (w[:, 0] if w is not None else None)

    def forward(self, src: torch.Tensor, tgt_in: torch.Tensor):
        """Teacher forcing: returns logits (B, T_out, V) and attention weights (B, T_out, T_enc) (None without attention)."""
        enc, s = self.encode(src)
        logits, weights = [], []
        for t in range(tgt_in.shape[1]):
            lg, s, w = self.step(tgt_in[:, t], s, enc)
            logits.append(lg)
            weights.append(w)
        return torch.stack(logits, 1), (torch.stack(weights, 1) if self.use_attention else None)

    @torch.no_grad()
    def greedy_decode(self, src: torch.Tensor, length: int):
        """Feed back the most likely token at every step. Returns (tokens (B, length), weights or None)."""
        enc, s = self.encode(src)
        y = torch.full((src.shape[0],), PAD_BOS)
        toks, weights = [], []
        for _ in range(length):
            lg, s, w = self.step(y, s, enc)
            y = lg.argmax(-1)
            toks.append(y)
            weights.append(w)
        return torch.stack(toks, 1), (torch.stack(weights, 1) if self.use_attention else None)


def train_reversal_gru(use_attention: bool, length: int, steps: int = 1500, batch: int = 64, lr: float = 3e-3,
                       seed: int = 0, hidden: int = 64):
    """Teacher-forced cross-entropy on fresh random batches. Returns (model, losses)."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Seq2SeqGRU(use_attention, hidden)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        src, tgt_in, tgt = reversal_data(batch, length, gen)
        logits, _ = model(src, tgt_in)
        loss = nn.functional.cross_entropy(logits.reshape(-1, VOCAB), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        losses.append(loss.item())
    model.eval()
    return model, losses


def reversal_accuracy_gru(model: Seq2SeqGRU, length: int, n: int = 1000, seed: int = 123):
    """(token accuracy, whole-sequence accuracy) of greedy decoding on fresh sequences."""
    src, _, tgt = reversal_data(n, length, torch.Generator().manual_seed(seed))
    pred, _ = model.greedy_decode(src, length)
    return (pred == tgt).float().mean().item(), (pred == tgt).all(1).float().mean().item()
