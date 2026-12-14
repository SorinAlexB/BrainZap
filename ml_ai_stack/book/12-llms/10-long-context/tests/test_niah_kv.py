import pytest

from long_context import kv_cache_bytes
from niah_kv import kv_cache_interleaved, kv_cache_shared, needle_trial, niah_grid


def test_sharing_formula():
    full = kv_cache_bytes(80, 8, 128, 32768)
    assert kv_cache_shared(80, 8, 128, 32768, share_every=1) == full
    assert kv_cache_shared(80, 8, 128, 32768, share_every=2) == full // 2
    assert kv_cache_shared(80, 8, 128, 32768, share_every=3) == kv_cache_bytes(27, 8, 128, 32768)  # 27 = ceil(80/3)


def test_interleaved_formula():
    L, seq, w = 60, 100_000, 4096
    got = kv_cache_interleaved(L, 8, 128, seq, window=w, global_every=6)
    assert got == kv_cache_bytes(10, 8, 128, seq) + kv_cache_bytes(50, 8, 128, w)
    # a window longer than the text changes nothing
    assert kv_cache_interleaved(L, 8, 128, 1000, window=4096, global_every=6) == kv_cache_bytes(L, 8, 128, 1000)


def test_needle_is_found_with_a_sharp_reader_and_lost_with_a_blunt_one():
    assert all(needle_trial(200, d, beta=30.0, seed=1) for d in (0.0, 0.5, 1.0))
    wins = sum(needle_trial(2000, 0.5, beta=1.0, seed=s) for s in range(20))
    assert wins <= 2


def test_grid_shape_and_length_effect():
    grid = niah_grid([100, 3000], [0.0, 0.5, 1.0], beta=9.0, trials=12)
    assert len(grid) == 3 and all(len(r) == 2 for r in grid)
    assert all(r[0] >= r[1] for r in grid)


def test_edge_bonus_makes_the_middle_hardest():
    grid = niah_grid([2000], [0.0, 0.5, 1.0], beta=6.0, edge_bonus=3.0, trials=20)
    assert grid[1][0] <= grid[0][0] and grid[1][0] <= grid[2][0]
