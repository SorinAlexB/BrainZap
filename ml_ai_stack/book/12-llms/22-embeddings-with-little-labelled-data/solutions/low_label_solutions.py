"""Solutions for chapter 12.22 exercises."""
from __future__ import annotations

import torch

from low_label_embed import delete_tokens, neighbour_pairs, random_pairs


def deletion_rate(before: torch.Tensor, after: torch.Tensor, special_ids=(0, 1, 2)) -> float:
    """Exercise 1. Fraction of the ordinary (non-special) tokens that were deleted, over the whole batch."""
    def ordinary(x):
        m = torch.ones_like(x, dtype=torch.bool)
        for s in special_ids:
            m &= x != s
        return int(m.sum())
    n = ordinary(before)
    return 1.0 - ordinary(after) / n


def keeps_one_token(before: torch.Tensor, after: torch.Tensor, special_ids=(0, 1, 2)) -> bool:
    """Exercise 2. True if every row with at least one ordinary token still has one after deletion."""
    for b, a in zip(before, after):
        has = any(int(x) not in special_ids for x in b)
        kept = any(int(x) not in special_ids for x in a)
        if has and not kept:
            return False
    return True


def decoder_memory_shape(model, ids: torch.Tensor) -> tuple[int, ...]:
    """Exercise 3. The shape of the memory the TSDAE decoder attends to, without running the decoder."""
    return tuple(model.sentence_vector(ids).unsqueeze(1).shape)


def mixed_pairs(emb: torch.Tensor, n_random: int, k: int, seed: int = 0) -> list[tuple[int, int]]:
    """Exercise 4. Random pairs plus k-nearest-neighbour pairs, with duplicates (also reversed ones) removed."""
    seen, out = set(), []
    for i, j in random_pairs(len(emb), n_random, seed) + neighbour_pairs(emb, k):
        key = (min(i, j), max(i, j))
        if key not in seen:
            seen.add(key)
            out.append((i, j))
    return out


def simcse_loss_pair(model, ids: torch.Tensor, temperature: float = 0.05) -> tuple[float, float]:
    """Exercise 5. The SimCSE loss of one batch with dropout active (train mode) and with it switched off (eval mode)."""
    from contrastive_embed import info_nce_symmetric
    with torch.no_grad():
        model.train()
        on = info_nce_symmetric(model(ids), model(ids), temperature).item()
        model.eval()
        off = info_nce_symmetric(model(ids), model(ids), temperature).item()
    return on, off
