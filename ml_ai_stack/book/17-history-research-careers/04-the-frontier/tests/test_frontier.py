import numpy as np
import pytest
from math import comb

from frontier import (compute_optimal, kv_cache_bytes, majority_vote_accuracy,
                      majority_vote_mixed, pass_at_k, train_flops, weights_bytes)
from frontier_solutions import max_batch_size, pass_at_k_check


def test_train_flops_chinchilla_scale():
    assert train_flops(70e9, 1.4e12) == pytest.approx(5.88e23)


def test_compute_optimal_roundtrip():
    n, d = compute_optimal(5.88e23)
    assert n == pytest.approx(70e9, rel=1e-9) and d == pytest.approx(1.4e12, rel=1e-9)
    assert train_flops(n, d) == pytest.approx(5.88e23)


def test_compute_optimal_scales_as_sqrt():
    n1, _ = compute_optimal(1e22)
    n2, _ = compute_optimal(1e24)
    assert n2 / n1 == pytest.approx(10.0)


def test_compute_optimal_rejects_bad_input():
    with pytest.raises(ValueError):
        compute_optimal(0)


def test_memory_formulas():
    assert weights_bytes(7e9) == 14e9
    assert kv_cache_bytes(32, 32, 128, 4096) == 2 * 1024**3
    assert kv_cache_bytes(32, 8, 128, 4096) == kv_cache_bytes(32, 32, 128, 4096) / 4
    assert kv_cache_bytes(32, 32, 128, 4096, batch=3) == 3 * kv_cache_bytes(32, 32, 128, 4096)


def test_pass_at_k_basics():
    assert pass_at_k(100, 20, 1) == pytest.approx(0.2)
    assert pass_at_k(10, 0, 5) == 0.0
    assert pass_at_k(10, 3, 8) == 1.0
    assert pass_at_k(10, 3, 5) == pytest.approx(1 - comb(7, 5) / comb(10, 5))
    with pytest.raises(ValueError):
        pass_at_k(5, 2, 6)


def test_pass_at_k_monotone_in_k():
    vals = [pass_at_k(50, 5, k) for k in (1, 2, 5, 10, 40)]
    assert vals == sorted(vals)


def test_majority_vote():
    assert majority_vote_accuracy(0.6, 1) == pytest.approx(0.6)
    assert majority_vote_accuracy(0.6, 3) == pytest.approx(0.648)
    assert majority_vote_accuracy(0.4, 21) < 0.4
    assert majority_vote_accuracy(0.5, 9) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        majority_vote_accuracy(0.6, 4)


def test_majority_vote_matches_simulation():
    rng = np.random.default_rng(0)
    sims = (rng.random((100000, 5)) < 0.6).sum(axis=1) >= 3
    assert sims.mean() == pytest.approx(majority_vote_accuracy(0.6, 5), abs=0.01)


def test_solutions():
    assert max_batch_size(80, 7e9, 32, 32, 128, 4096) == 30
    assert max_batch_size(10, 7e9, 32, 32, 128, 4096) == 0
    est, truth = pass_at_k_check(0.3, 10, 4, problems=5000)
    assert est == pytest.approx(truth, abs=0.02)
    # mixed difficulty: voting helps easy questions and hurts hard ones
    easy, hard = np.full(50, 0.8), np.full(50, 0.3)
    assert majority_vote_mixed(easy, 15) > 0.8 and majority_vote_mixed(hard, 15) < 0.3
