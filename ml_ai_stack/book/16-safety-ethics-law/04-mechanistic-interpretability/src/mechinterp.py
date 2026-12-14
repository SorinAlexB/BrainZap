"""A tiny attention-only transformer trained on key-value retrieval, with the
standard interpretability tools built on top: activation cache, logit lens,
direct logit attribution, linear probes and activation patching.

Task. A sequence is  k1 v1 k2 v2 ... kn vn q  where the keys are distinct and
q is one of them. The model must output the value that followed q.
Keys are tokens 0..N_KEYS-1, values are tokens N_KEYS..N_KEYS+N_VALUES-1.

There is no layer norm and no MLP, so the residual stream is an exact sum of
the embedding and every head's output, and logits are exactly linear in those
parts. That makes attribution exact."""
from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

N_KEYS = 8
N_VALUES = 8
N_PAIRS = 3
SEQ_LEN = 2 * N_PAIRS + 1
VOCAB = N_KEYS + N_VALUES


def make_batch(rng: np.random.Generator, n: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (tokens, answers): tokens has shape (n, SEQ_LEN)."""
    tokens = np.zeros((n, SEQ_LEN), dtype=np.int64)
    answers = np.zeros(n, dtype=np.int64)
    for i in range(n):
        keys = rng.choice(N_KEYS, size=N_PAIRS, replace=False)
        values = N_KEYS + rng.integers(0, N_VALUES, size=N_PAIRS)
        tokens[i, 0:2 * N_PAIRS:2] = keys
        tokens[i, 1:2 * N_PAIRS:2] = values
        j = rng.integers(0, N_PAIRS)
        tokens[i, -1] = keys[j]
        answers[i] = values[j]
    return torch.tensor(tokens), torch.tensor(answers)


class TinyTransformer(nn.Module):
    """Attention-only transformer. Heads are written out by hand (no nn.MultiheadAttention)
    so that each head's output can be read and replaced."""

    def __init__(self, d_model: int = 32, n_layers: int = 2, n_heads: int = 2,
                 d_head: int = 16, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.d_model, self.n_layers, self.n_heads, self.d_head = d_model, n_layers, n_heads, d_head
        init = lambda *shape: nn.Parameter(torch.randn(*shape, generator=g) / math.sqrt(shape[-2] if len(shape) > 1 else 1))
        self.W_E = nn.Parameter(torch.randn(VOCAB, d_model, generator=g) * 0.3)
        self.W_pos = nn.Parameter(torch.randn(SEQ_LEN, d_model, generator=g) * 0.3)
        self.W_Q = nn.ParameterList([init(n_heads, d_model, d_head) for _ in range(n_layers)])
        self.W_K = nn.ParameterList([init(n_heads, d_model, d_head) for _ in range(n_layers)])
        self.W_V = nn.ParameterList([init(n_heads, d_model, d_head) for _ in range(n_layers)])
        self.W_O = nn.ParameterList([init(n_heads, d_head, d_model) for _ in range(n_layers)])
        self.W_U = nn.Parameter(torch.randn(d_model, VOCAB, generator=g) / math.sqrt(d_model))

    def forward(self, tokens: torch.Tensor, patches: dict | None = None, cache: dict | None = None):
        """Return logits of shape (batch, seq, vocab).

        cache, if given, is filled with 'resid_pre.L' (input of layer L), 'resid_final',
        'pattern.L' (batch, head, query, key) and 'head_out.L' (batch, seq, head, d_model).
        patches maps a cache name to a function that takes that tensor and returns a
        replacement; it is applied before the tensor is used."""
        patches = patches or {}

        def hook(name, x):
            if name in patches:
                x = patches[name](x)
            if cache is not None:
                cache[name] = x
            return x

        T = tokens.shape[1]
        resid = self.W_E[tokens] + self.W_pos[:T]
        mask = torch.tril(torch.ones(T, T, dtype=torch.bool))
        for layer in range(self.n_layers):
            resid = hook(f"resid_pre.{layer}", resid)
            q = torch.einsum("btd,hde->bhte", resid, self.W_Q[layer])
            k = torch.einsum("btd,hde->bhte", resid, self.W_K[layer])
            v = torch.einsum("btd,hde->bhte", resid, self.W_V[layer])
            scores = q @ k.transpose(-1, -2) / math.sqrt(self.d_head)
            scores = scores.masked_fill(~mask, float("-inf"))
            pattern = hook(f"pattern.{layer}", scores.softmax(dim=-1))
            z = pattern @ v                                   # (b, h, t, d_head)
            head_out = torch.einsum("bhte,hed->bthd", z, self.W_O[layer])
            head_out = hook(f"head_out.{layer}", head_out)
            resid = resid + head_out.sum(dim=2)
        resid = hook("resid_final", resid)
        return resid @ self.W_U


def train_model(steps: int = 1500, batch: int = 128, lr: float = 3e-3, seed: int = 0,
                **model_kwargs) -> TinyTransformer:
    """Train on fresh random batches; the loss is on the last position only."""
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = TinyTransformer(seed=seed, **model_kwargs)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    for _ in range(steps):
        tokens, answers = make_batch(rng, batch)
        loss = nn.functional.cross_entropy(model(tokens)[:, -1], answers)
        opt.zero_grad()
        loss.backward()
        opt.step()
    return model


@torch.no_grad()
def accuracy(model: TinyTransformer, n: int = 2000, seed: int = 123) -> float:
    tokens, answers = make_batch(np.random.default_rng(seed), n)
    return float((model(tokens)[:, -1].argmax(-1) == answers).float().mean())


@torch.no_grad()
def logit_lens(model: TinyTransformer, tokens: torch.Tensor, position: int = -1) -> list[torch.Tensor]:
    """Unembed the residual stream before every layer and after the last one.
    Returns n_layers + 1 tensors of shape (batch, vocab)."""
    cache: dict = {}
    model(tokens, cache=cache)
    names = [f"resid_pre.{l}" for l in range(model.n_layers)] + ["resid_final"]
    return [cache[n][:, position] @ model.W_U for n in names]


@torch.no_grad()
def direct_logit_attribution(model: TinyTransformer, tokens: torch.Tensor, answers: torch.Tensor,
                             competitor: torch.Tensor) -> dict[str, float]:
    """Mean over the batch of how much each component pushes the logit of `answers`
    above the logit of `competitor`, at the last position. Exact because the logits
    are a sum over components. Keys: 'embed', 'L{l}H{h}'."""
    cache: dict = {}
    model(tokens, cache=cache)
    direction = model.W_U[:, answers] - model.W_U[:, competitor]          # (d_model, batch)
    out = {"embed": float(torch.einsum("bd,db->b", cache["resid_pre.0"][:, -1], direction).mean())}
    for l in range(model.n_layers):
        contrib = torch.einsum("bhd,db->bh", cache[f"head_out.{l}"][:, -1], direction)
        for h in range(model.n_heads):
            out[f"L{l}H{h}"] = float(contrib[:, h].mean())
    return out


def logit_diff(logits: torch.Tensor, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """logit[a] - logit[b] at the last position, per example."""
    idx = torch.arange(len(a))
    return logits[idx, -1, a] - logits[idx, -1, b]


@torch.no_grad()
def patch_head(model: TinyTransformer, clean: torch.Tensor, corrupt: torch.Tensor,
               layer: int, head: int, position: int | None,
               clean_ans: torch.Tensor, corrupt_ans: torch.Tensor) -> float:
    """Activation patching of one head's output. Run `corrupt`, but replace head
    (layer, head)'s output at `position` (None = all positions) with its value from
    the clean run. Returns the mean fraction of the clean-vs-corrupt logit
    difference that is restored: 0 = no effect, 1 = fully restored."""
    clean_cache: dict = {}
    clean_logits = model(clean, cache=clean_cache)
    corrupt_logits = model(corrupt)
    name = f"head_out.{layer}"
    saved = clean_cache[name]

    def replace(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        sl = slice(None) if position is None else position
        x[:, sl, head] = saved[:, sl, head]
        return x

    patched = model(corrupt, patches={name: replace})
    ld_clean = logit_diff(clean_logits, clean_ans, corrupt_ans)
    ld_corrupt = logit_diff(corrupt_logits, clean_ans, corrupt_ans)
    ld_patched = logit_diff(patched, clean_ans, corrupt_ans)
    return float(((ld_patched - ld_corrupt) / (ld_clean - ld_corrupt)).mean())


def swap_two_keys(tokens: torch.Tensor, rng: np.random.Generator) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build corrupted prompts by swapping two keys that are not the query, so
    the key-value pairing changes but token statistics do not. Returns
    (corrupted tokens, clean answers, corrupted answers); examples where the
    answer would not change are dropped by the caller via the answer pair."""
    corrupt = tokens.clone()
    clean_ans = torch.zeros(len(tokens), dtype=torch.long)
    corrupt_ans = torch.zeros(len(tokens), dtype=torch.long)
    for i in range(len(tokens)):
        row = tokens[i]
        q = row[-1].item()
        qpos = int((row[0:2 * N_PAIRS:2] == q).nonzero()[0]) * 2
        others = [p for p in range(0, 2 * N_PAIRS, 2) if p != qpos]
        # swap the query's key with another key: now q labels another pair's value
        other = others[rng.integers(0, len(others))]
        corrupt[i, qpos], corrupt[i, other] = row[other].item(), row[qpos].item()
        clean_ans[i] = row[qpos + 1]
        corrupt_ans[i] = row[other + 1]
    return corrupt, clean_ans, corrupt_ans


@torch.no_grad()
def attention_on_matching_value(model: TinyTransformer, tokens: torch.Tensor,
                                layer: int, head: int) -> float:
    """Mean attention that the last position pays to the value token that follows
    the key equal to the query."""
    cache: dict = {}
    model(tokens, cache=cache)
    keys = tokens[:, 0:2 * N_PAIRS:2]
    match = (keys == tokens[:, -1:]).float().argmax(dim=1)
    weights = cache[f"pattern.{layer}"][:, head, -1]
    return float(weights[torch.arange(len(tokens)), 2 * match + 1].mean())


@torch.no_grad()
def ablate_head_accuracy(model: TinyTransformer, tokens: torch.Tensor, answers: torch.Tensor,
                         layer: int, head: int) -> float:
    """Accuracy when one head's output is set to zero everywhere (zero ablation)."""
    def zero(x: torch.Tensor) -> torch.Tensor:
        x = x.clone()
        x[:, :, head] = 0.0
        return x

    logits = model(tokens, patches={f"head_out.{layer}": zero})
    return float((logits[:, -1].argmax(-1) == answers).float().mean())


@torch.no_grad()
def probe_features(model: TinyTransformer, tokens: torch.Tensor, stage: str, position: int) -> np.ndarray:
    """Residual-stream vectors at `stage` ('resid_pre.L' or 'resid_final') and `position`."""
    cache: dict = {}
    model(tokens, cache=cache)
    return cache[stage][:, position].numpy()


@torch.no_grad()
def ov_copy_score(model: TinyTransformer, layer: int, head: int) -> float:
    """Mean diagonal minus mean off-diagonal of the 8x8 matrix
    E_v W_V W_O W_U[:, values]: positive means the head, reading a value token's
    embedding, raises that same token's logit (it copies)."""
    E = model.W_E[N_KEYS:]
    U = model.W_U[:, N_KEYS:]
    M = E @ model.W_V[layer][head] @ model.W_O[layer][head] @ U
    n = M.shape[0]
    return float(M.diag().mean() - (M.sum() - M.diag().sum()) / (n * n - n))


@torch.no_grad()
def qk_match_matrix(model: TinyTransformer, layer: int, head: int,
                    writer: tuple[int, int] = (0, 0)) -> torch.Tensor:
    """Score matrix S[q, k] between a query token q at the last position of `layer`
    and a key token k whose identity was copied into a value position by head
    `writer` of an earlier layer (K-composition). Ignores positional terms and other
    heads, so it is an approximation read directly from the weights."""
    wl, wh = writer
    q = model.W_E[:N_KEYS] @ model.W_Q[layer][head]
    stored = model.W_E[:N_KEYS] @ model.W_V[wl][wh] @ model.W_O[wl][wh]
    k = stored @ model.W_K[layer][head]
    return q @ k.T / math.sqrt(model.d_head)
