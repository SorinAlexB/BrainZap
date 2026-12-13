"""Solutions to the exercises of chapter 12.3 Encoder models: BERT.

Exercise 5 (written). For original [3, 7, 7, 2] and repaired [3, 9, 7, 5] the labels are [0, 1, 0, 1]. A masked position
where the generator happens to sample the original token gets label 0: the text there is real, so the discriminator is
right to call it original. A discriminator can therefore never be perfect where the generator is good: the better the
generator, the more of its repairs are indistinguishable from the original text.

Exercise 6 (written). With V = 30,000, P = 512, H = 768, L = 12, E = 128: BERT has 108,489,216 parameters, ALBERT with a
shared block 11,094,016, a ratio of 0.102. The factorised embedding removes 19,428,608 parameters of the
embedding tables; sharing removes eleven blocks of 7,087,872 parameters each (77,966,592 in total), so on this
configuration sharing gives most of the saving.
"""
from __future__ import annotations

import math

import torch

from bert_mini import Encoder, MaskedLM, SelfAttention


# Exercise 1 -----------------------------------------------------------------------------------
def mask_rates(p: float = 0.15, n_ordinary: int = 114) -> dict[str, float]:
    """Expected share of ordinary (non-special) positions that end up in each state.

    A position is chosen with probability p. A chosen position becomes [MASK] with probability 0.8,
    a uniformly random ordinary token with probability 0.1 (which is the original token with
    probability 1/n_ordinary), and stays unchanged with probability 0.1.

    Written answer: with p = 0.15, 12% of word positions show [MASK], about 1.5% show a different
    random token, and the other ~86.5% look exactly like real text (85% never chosen, 1.5% chosen
    but kept). The model is graded on all 15% chosen positions; the 1.5% that are graded but
    visible are what force it to keep a good vector even for tokens it can see.
    """
    random_changed = p * 0.1 * (1 - 1 / n_ordinary)
    return {
        "target": p,
        "mask": p * 0.8,
        "random_changed": random_changed,
        "target_unchanged": p * 0.1 + p * 0.1 / n_ordinary,
        "input_unchanged": 1 - p * 0.8 - random_changed,
    }


# Exercise 2 -----------------------------------------------------------------------------------
def encoder_param_count(vocab_size: int, max_len: int, d: int, n_layers: int,
                        n_segments: int = 0, pooler: bool = False) -> int:
    """Parameters of a pre-norm or post-norm BERT-style encoder with a 4d feed-forward layer.

    Embeddings: V*d tokens + max_len*d positions + n_segments*d segments + one LayerNorm (2d).
    Per block: attention 4d^2 + 4d (q, k, v, out with biases), feed-forward 8d^2 + 5d,
    two LayerNorms 4d, so 12d^2 + 13d. Optional pooler (BERT's tanh layer on [CLS]): d^2 + d.

    The embedding LayerNorm sits at the input in BERT and at the output in bert_mini.Encoder;
    either way it is one LayerNorm. For BERT-base (V = 30,522, 512 positions, 2 segments,
    d = 768, 12 layers, pooler) this gives 109,482,240, the "110M" of the paper.
    """
    emb = (vocab_size + max_len + n_segments) * d + 2 * d
    block = 12 * d * d + 13 * d
    return emb + n_layers * block + (d * d + d if pooler else 0)


# Exercise 3 -----------------------------------------------------------------------------------
class CausalSelfAttention(SelfAttention):
    """The chapter's attention with a causal mask added: position t sees only positions <= t."""

    def forward(self, x: torch.Tensor, pad_mask: torch.Tensor) -> torch.Tensor:
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.h, self.dh).permute(2, 0, 3, 1, 4)
        scores = q @ k.transpose(-2, -1) / math.sqrt(self.dh)
        future = torch.triu(torch.ones(T, T, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(pad_mask[:, None, None, :] | future, float("-inf"))
        w = self.drop(torch.softmax(scores, dim=-1))
        return self.out((w @ v).transpose(1, 2).reshape(B, T, D))


def make_causal(encoder: Encoder) -> Encoder:
    """Swap every attention layer of `encoder` for a causal one with the same weights (in place)."""
    for block in encoder.blocks:
        causal = CausalSelfAttention(encoder.cfg)
        causal.load_state_dict(block.attn.state_dict())
        block.attn = causal
    return encoder


@torch.no_grad()
def changed_positions(encoder: Encoder, ids_a: torch.Tensor, ids_b: torch.Tensor, tol: float = 1e-6) -> list[int]:
    """Positions whose output vector differs between two inputs of shape (1, T)."""
    encoder.eval()
    diff = (encoder(ids_a) - encoder(ids_b)).norm(dim=-1)[0]
    return [i for i, v in enumerate(diff.tolist()) if v > tol]


# Exercise 4 -----------------------------------------------------------------------------------
@torch.no_grad()
def pseudo_log_likelihood(model: MaskedLM, ids: torch.Tensor, mask_id: int, special_ids: list[int]) -> float:
    """Sum over ordinary positions i of log P(x_i | x with position i replaced by [MASK]).

    `ids` has shape (T,). One forward pass per scored position, done as one batch.
    """
    model.eval()
    special = torch.zeros_like(ids, dtype=torch.bool)
    for s in special_ids:
        special |= ids == s
    positions = (~special).nonzero().flatten()
    batch = ids.repeat(len(positions), 1)
    batch[torch.arange(len(positions)), positions] = mask_id
    logp = model(batch).log_softmax(-1)
    return logp[torch.arange(len(positions)), positions, ids[positions]].sum().item()


WRITTEN_ANSWERS = """
Exercise 2: BERT-base has 109,482,240 parameters; the token table is 30,522 * 768 = 23,440,896 of them,
about 21%.

Exercise 4: the PLL terms each condition on a different context (all other tokens), so they do not
chain into one joint distribution; summed over all possible sentences, exp(PLL) does not add up to 1.
It still ranks sentences well. Scoring one sentence of n tokens costs n forward passes (one per masked
position, batched here), where a GPT needs one pass to get every log P(x_t | x_<t).
"""


# Exercise 5 -----------------------------------------------------------------------------------
def replaced_labels(original, repaired) -> list[int]:
    """1 where the repaired token differs from the original, else 0."""
    return [int(a != b) for a, b in zip(original, repaired)]


# Exercise 6 -----------------------------------------------------------------------------------
def albert_ratio(V: int, P: int, H: int, L: int, E: int) -> float:
    """ALBERT (factorised embedding of width E, one shared block) parameters divided by BERT's."""
    from encoder_family import encoder_params
    return encoder_params(V, P, H, L, e=E, shared=True) / encoder_params(V, P, H, L)
