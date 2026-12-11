"""Reference solutions for the chapter 9.5 exercises.

Exercise 1 (numbers). With the formulas below, the toy model of the chapter has
169,803 parameters, the same as count_parameters. The Transformer base model
(d_model = 512, d_ff = 2048, 6 + 6 layers, one shared 37,000-token embedding used
for source, target and output) comes to about 63.1 million. The paper's Table 3
reports 65 million; it gives the vocabulary only as "about 37000 tokens" and does
not list exactly what it counted, so the figures agree to within a few percent.
About 30% of the base model is the embedding table.

Exercise 3 (numbers). For d_model = 512 and warmup = 4000 the learning rate rises
linearly to its peak 512^-0.5 * 4000^-0.5 = 7.0e-4 at step 4000, then decays like
1/sqrt(step): 3.5e-4 at step 16,000.

Exercise 2. M_k is block diagonal with 2 x 2 rotation blocks, so M_k^T M_k = I:
moving k positions turns every clock hand by k * w_i and keeps every length.

Exercise 3. The rate is largest at step = warmup.

Exercise 4 (numbers). The loss is the cross-entropy H(q, p) = H(q) + KL(q || p) against
the smoothed target q, which is smallest (KL = 0) when p = q. With eps = 0.1 and K = 11,
H(q) = 0.514 nats. The model is pushed not to put all its mass on one class, which keeps
logits from growing without bound.

Exercise 5 (numbers). With train_addition(steps=3000) (batch 128, Adam, lr 1e-3,
seed 0, about 85 s on one CPU thread) the model adds two 3-digit numbers with
91.6% of 1,000 held-out sums exactly right. Writing the sum least significant
digit first lets the decoder produce each digit after it has seen the carry
from the previous one, the same order as written addition.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from transformer_tiny import Seq2SeqTransformer


# ---- Exercise 1 ---------------------------------------------------------------------------------

def encoder_layer_params(d_model: int, d_ff: int) -> int:
    """Self-attention (4 E^2 + 4 E), feed-forward (2 E d_ff + d_ff + E), two layer norms (4 E)."""
    E = d_model
    return (4 * E * E + 4 * E) + (2 * E * d_ff + d_ff + E) + 4 * E


def decoder_layer_params(d_model: int, d_ff: int) -> int:
    """Two attention blocks, one feed-forward network, three layer norms."""
    E = d_model
    return 2 * (4 * E * E + 4 * E) + (2 * E * d_ff + d_ff + E) + 6 * E


def transformer_param_count(vocab: int, d_model: int, d_ff: int, n_layers: int,
                            shared_embeddings: bool = False, final_norms: bool = True) -> int:
    """Parameters of an encoder-decoder Transformer with n_layers encoder and decoder layers.

    shared_embeddings=False: separate source and target embeddings and an output layer with bias,
    as in Seq2SeqTransformer. True: one table used three times (the paper's setup), no output bias.
    """
    layers = n_layers * (encoder_layer_params(d_model, d_ff) + decoder_layer_params(d_model, d_ff))
    norms = 4 * d_model if final_norms else 0
    if shared_embeddings:
        emb = vocab * d_model
    else:
        emb = 2 * vocab * d_model + (d_model * vocab + vocab)
    return layers + norms + emb


# ---- Exercise 2 ---------------------------------------------------------------------------------

def pe_shift_matrix(k: int, d: int) -> torch.Tensor:
    """The (d x d) matrix M_k with PE[pos + k] = M_k @ PE[pos] for every pos.

    Each pair (sin(pos w), cos(pos w)) is rotated by the angle k w:
    sin((pos + k) w) = sin(pos w) cos(k w) + cos(pos w) sin(k w)
    cos((pos + k) w) = cos(pos w) cos(k w) - sin(pos w) sin(k w)
    """
    freq = torch.exp(-math.log(10000.0) * torch.arange(0, d, 2, dtype=torch.float64) / d)
    M = torch.zeros(d, d, dtype=torch.float64)
    for i, w in enumerate(freq.tolist()):
        c, s = math.cos(k * w), math.sin(k * w)
        M[2 * i, 2 * i], M[2 * i, 2 * i + 1] = c, s
        M[2 * i + 1, 2 * i], M[2 * i + 1, 2 * i + 1] = -s, c
    return M


# ---- Exercise 3 ---------------------------------------------------------------------------------

def noam_lr(step: int, d_model: int = 512, warmup: int = 4000) -> float:
    """The paper's schedule: d_model^-0.5 * min(step^-0.5, step * warmup^-1.5), steps from 1."""
    return d_model ** -0.5 * min(step ** -0.5, step * warmup ** -1.5)


# ---- Exercise 4 ---------------------------------------------------------------------------------

def label_smoothed_ce(logits: torch.Tensor, target: torch.Tensor, eps: float = 0.1) -> torch.Tensor:
    """Cross-entropy against (1 - eps) * one_hot(target) + eps / K, averaged over rows.

    Matches torch.nn.functional.cross_entropy(logits, target, label_smoothing=eps).
    """
    K = logits.shape[-1]
    logp = torch.log_softmax(logits, dim=-1)
    q = torch.full_like(logp, eps / K)
    q.scatter_add_(-1, target[:, None], torch.full_like(logp[:, :1], 1 - eps))
    return -(q * logp).sum(-1).mean()


# ---- Exercise 5 ---------------------------------------------------------------------------------

PLUS, ADD_BOS, ADD_VOCAB = 10, 11, 12


def _digits(n: torch.Tensor, k: int) -> torch.Tensor:
    """(batch,) integers -> (batch, k) digits, most significant first."""
    return torch.stack([(n // 10 ** i) % 10 for i in reversed(range(k))], dim=1)


def addition_batch(batch: int, digits: int, generator: torch.Generator):
    """src = 'a + b' as digit tokens; tgt = a + b with digits+1 digits, least significant first."""
    a = torch.randint(0, 10 ** digits, (batch,), generator=generator)
    b = torch.randint(0, 10 ** digits, (batch,), generator=generator)
    src = torch.cat([_digits(a, digits), torch.full((batch, 1), PLUS), _digits(b, digits)], dim=1)
    tgt = _digits(a + b, digits + 1).flip(1)
    tgt_in = torch.cat([torch.full((batch, 1), ADD_BOS), tgt[:, :-1]], dim=1)
    return src, tgt_in, tgt


def decode_sum(tgt: torch.Tensor) -> torch.Tensor:
    """Least-significant-first digits -> integers."""
    powers = 10 ** torch.arange(tgt.shape[1])
    return (tgt * powers).sum(1)


def train_addition(steps: int = 3000, digits: int = 3, batch: int = 128, lr: float = 1e-3,
                   seed: int = 0) -> tuple[Seq2SeqTransformer, list[float]]:
    """Teacher-forced training of the chapter's Seq2SeqTransformer on random sums."""
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(seed)
    model = Seq2SeqTransformer(ADD_VOCAB)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    losses = []
    for _ in range(steps):
        src, tgt_in, tgt = addition_batch(batch, digits, gen)
        loss = nn.functional.cross_entropy(model(src, tgt_in).reshape(-1, ADD_VOCAB), tgt.reshape(-1))
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    return model, losses


def addition_accuracy(model: Seq2SeqTransformer, n: int = 1000, digits: int = 3, seed: int = 123) -> float:
    """Fraction of held-out sums decoded exactly by greedy decoding."""
    src, _, tgt = addition_batch(n, digits, torch.Generator().manual_seed(seed))
    pred = model.greedy_decode(src, ADD_BOS, digits + 1)
    return (pred == tgt).all(1).float().mean().item()
