import math

import torch

from sparse_attention_masks import (banded_mask, dense_mask, fixed_mask, masked_reference, reach_of_last_token,
                                    sdpa_with_mask, strided_mask, strided_pairs_formula)


def test_strided_pair_count_matches_formula():
    for n, s in [(10, 3), (64, 8), (100, 10), (7, 20)]:
        assert strided_mask(n, s).sum().item() == strided_pairs_formula(n, s)


def test_strided_growth_is_n_root_n():
    ratios = [strided_pairs_formula(n, int(math.sqrt(n))) / n ** 1.5 for n in (256, 1024, 4096, 16384)]
    assert all(1.3 < r < 1.6 for r in ratios) and abs(ratios[-1] - ratios[-2]) < 0.02


def test_masks_are_causal_and_include_self():
    for m in (strided_mask(30, 5), fixed_mask(30, 5), banded_mask(30, 4)):
        assert not torch.triu(m, diagonal=1).any()
        assert m.diagonal().all()


def test_fixed_mask_blocks_and_summaries():
    m = fixed_mask(12, 4, summary=1)
    assert m[9, 8:10].all() and not m[9, 4:7].any()      # own block yes; earlier block's non-summary columns no
    assert m[9, 3] and m[9, 7]                           # the last column of each earlier block is visible


def test_reach_banded_vs_dense_vs_sparse():
    n, w = 64, 8
    assert reach_of_last_token([banded_mask(n, w)] * 3) == 3 * (w - 1) + 1
    assert reach_of_last_token([strided_mask(n, w)] * 2) == n
    for stack in ([banded_mask(n, w), dense_mask(n)], [dense_mask(n), banded_mask(n, w)],
                  [banded_mask(n, w), dense_mask(n), banded_mask(n, w)]):
        assert reach_of_last_token(stack) == n


def test_sdpa_equals_masked_reference():
    torch.manual_seed(0)
    q, k, v = (torch.randn(2, 3, 20, 8) for _ in range(3))
    for m in (strided_mask(20, 4), fixed_mask(20, 4), banded_mask(20, 5)):
        assert torch.allclose(sdpa_with_mask(q, k, v, m), masked_reference(q, k, v, m), atol=1e-5)
