"""T5's span-corruption objective (chapter 12.3) on the toy word corpus.

A sentence is cut into a few spans of consecutive tokens; each span in the input is replaced by one sentinel token
<s0>, <s1>, ...; the target lists the sentinels followed by the tokens they replaced, ending with <eos>.
"""
from __future__ import annotations

import torch


def span_corrupt(ids: list[int], rate: float, mean_span: float, sentinel0: int, eos: int, rng: torch.Generator):
    """Corrupt one token list. Returns (inputs, targets).

    n_noise = round(rate * len) tokens are corrupted, split into n_spans = max(1, round(n_noise / mean_span)) spans of random
    lengths (each at least 1); the other tokens form n_spans + 1 segments (possibly empty at the ends, each between spans at
    least 1). The same random partition idea as T5, without its rounding details."""
    n = len(ids)
    n_noise = min(max(1, round(rate * n)), n - 1)
    n_spans = max(1, min(round(n_noise / mean_span), n_noise, n - n_noise))
    span_lens = _random_partition(n_noise, n_spans, rng)
    n_keep = n - n_noise
    # n_spans + 1 segments of kept tokens; inner segments need at least one token so spans stay separate
    keep_lens = _random_partition(n_keep - (n_spans - 1), n_spans + 1, rng, minimum=0)
    keep_lens = [k + (1 if 0 < i < n_spans else 0) for i, k in enumerate(keep_lens)]
    inputs, targets, pos = [], [], 0
    for i in range(n_spans):
        inputs += ids[pos:pos + keep_lens[i]]
        pos += keep_lens[i]
        inputs.append(sentinel0 + i)
        targets += [sentinel0 + i] + ids[pos:pos + span_lens[i]]
        pos += span_lens[i]
    inputs += ids[pos:pos + keep_lens[n_spans]]
    return inputs, targets + [eos]


def _random_partition(total: int, parts: int, rng: torch.Generator, minimum: int = 1) -> list[int]:
    """Random composition of `total` into `parts` integers, each at least `minimum`."""
    free = total - minimum * parts
    if free < 0:
        raise ValueError("cannot split")
    if parts == 1:
        return [total]
    cuts = sorted(torch.randint(0, free + 1, (parts - 1,), generator=rng).tolist())
    pieces = [b - a for a, b in zip([0] + cuts, cuts + [free])]
    return [p + minimum for p in pieces]


def reconstruct(inputs: list[int], targets: list[int], sentinel0: int, n_sentinels: int, eos: int) -> list[int]:
    """Put the target spans back into the corrupted input in place of their sentinels."""
    spans, current, key = {}, None, None
    for t in targets:
        if t == eos:
            break
        if sentinel0 <= t < sentinel0 + n_sentinels:
            key = t
            spans[key] = []
        else:
            spans[key].append(t)
    out = []
    for t in inputs:
        out += spans[t] if t in spans else [t]
    return out


def pad(seqs: list[list[int]], length: int, pad_id: int = 0) -> torch.Tensor:
    return torch.tensor([s + [pad_id] * (length - len(s)) for s in seqs])
